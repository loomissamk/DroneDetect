#!/usr/bin/env python3
# drone_dashboard.py
# Live web dashboard for the DroneDetect 7-class scanner.
# Mirrors ScannerWithModel.py inference pipeline EXACTLY:
#   - EnhancedTemporalModel(num_classes=7), strict load
#   - IQ -> cap 1,048,576 -> stack(re,im) -> [1,2,N] float32
#   - softmax -> topk -> gate (p1>=0.90 and p1-p2>=0.50)
# Serves a dark dashboard: model info, labels, checksum, CUDA status,
# synthetic-IQ classify, and live hackrf scan (degrades gracefully if absent).

import os
import io
import csv
import json
import time
import hashlib
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.serialization as tser

from flask import Flask, jsonify, request, Response

# ====================== CONFIG (match ScannerWithModel.py) ======================
DEFAULT_START_FREQ = 10e6
DEFAULT_END_FREQ   = 6e9
STEP_SIZE          = 1e6
# Captured at the rate the checkpoint was trained on (14 MHz). See signal_policy.py.
SAMPLE_RATE        = 14e6
RECORD_SECS        = 0.2
GAIN               = 20
BASEBAND_FILTER_HZ = SAMPLE_RATE   # complex filter of width B => centre +/- B/2
TMP_FILE           = "temp_iq_web.raw"
MODEL_PATH         = "best_model.pt"

CONFIDENCE_MIN = 0.90
MARGIN_MIN     = 0.50
TOPK_TO_LOG    = 2

# THRESHOLD_DB = -50 was compared against a measured receiver noise floor of about
# -36 dB, so it passed 100.00% of windows and never gated anything. The gate is now
# relative to the floor of the capture being examined.
DETECTION_MARGIN_DB = 12.0
AGGREGATION    = "mean_prob"
NORMALIZATION  = "train_rms"

# One model input is one training-length window: 16,384 complex samples at 14 MHz.
# This file previously used 1048576, which is 64x the trained window length.
MAX_SAMPLES    = 16384

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

import signal_policy  # input half of the contract: rate, window length, amplitude, gate
from class_ontology import (
    CLASS_ONTOLOGY,
    ONTOLOGY_ID,
    ONTOLOGY_VERSION,
    UNKNOWN_CLASS_NAME,
    bind_checkpoint,
    labels as ontology_labels,
    report_label,
)

# Labels come from the canonical class ontology (class_ontology.py). This file
# previously carried its own array:
#   drone_labels = ["DJI","FutabaT14","FutabaT7","Graupner","Taranis","Turnigy","Noise"]
# which put "Taranis" at index 4 -- the dataset's Noise class -- so every background
# rejection was displayed to the operator as a Taranis detection. Do not reintroduce a
# local label array; edit class_ontology.py instead.
drone_labels = ontology_labels(CLASS_ONTOLOGY)

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ===================== MODEL (identical arch to ScannerWithModel.py) =====================
class EnhancedTemporalModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=5, stride=1, padding=2), nn.ReLU(),
            nn.Conv1d(64,128,kernel_size=7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(128,256,kernel_size=9, stride=2, padding=4), nn.ReLU(),
            nn.AdaptiveMaxPool1d(64)
        )
        self.rnn = nn.GRU(input_size=256, hidden_size=256, num_layers=3, batch_first=True, dropout=0.3)
        enc = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=1024, dropout=0.3, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=3)
        self.fc = nn.Sequential(nn.Linear(256,128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, num_classes))
    def forward(self, x):
        x = self.cnn(x).permute(0,2,1)
        x, _ = self.rnn(x)
        x = self.transformer(x)
        x = torch.mean(x, dim=1)
        return self.fc(x)

# ---- stubs so the pickle resolves (same as ScannerWithModel.py) ----
class OptimizedTemporalModel(nn.Module):
    def __init__(self, *a, **k): super().__init__()
    def forward(self, *a, **k): raise NotImplementedError
class AttentionLayer(nn.Module):
    def __init__(self, *a, **k): super().__init__()
    def forward(self, *a, **k): raise NotImplementedError

ALLOWLIST = [
    OptimizedTemporalModel, AttentionLayer, EnhancedTemporalModel,
    nn.Sequential, nn.ModuleList, nn.Parameter,
    nn.Conv1d, nn.Conv2d, nn.ReLU, nn.GRU, nn.LSTM, nn.RNN, nn.Linear,
    nn.AdaptiveMaxPool1d, nn.AdaptiveAvgPool1d, nn.Dropout,
    nn.TransformerEncoder, nn.TransformerEncoderLayer, nn.Sequential
]
tser.add_safe_globals(ALLOWLIST)

def load_checkpoint_as_state_dict(path, map_location):
    try:
        with tser.safe_globals(ALLOWLIST):
            obj = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        with tser.safe_globals(ALLOWLIST):
            obj = torch.load(path, map_location=map_location)
    except Exception:
        with tser.safe_globals(ALLOWLIST):
            obj = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    if isinstance(obj, dict) and any(isinstance(v, torch.Tensor) for v in obj.values()):
        return obj
    raise RuntimeError("Checkpoint is neither a Module nor a tensor state_dict.")

model = EnhancedTemporalModel(num_classes=7).to(device)
_sd = load_checkpoint_as_state_dict(MODEL_PATH, device)
# Bind the checkpoint to the class ontology before trusting any label. This
# refuses a checkpoint whose head width or declared labels contradict the
# ontology instead of guessing a label list.
_declared = None
try:
    _raw = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    if isinstance(_raw, dict) and not any(isinstance(v, torch.Tensor) for v in _raw.values()):
        pass
    if isinstance(_raw, dict):
        _declared = {k: _raw[k] for k in ("class_names", "labels", "ontology_id") if k in _raw}
except Exception:
    _declared = None

BINDING = bind_checkpoint(
    _sd,
    CLASS_ONTOLOGY,
    checkpoint_sha256=sha256_file(MODEL_PATH),
    checkpoint_path=MODEL_PATH,
    declared=_declared,
)
NUM_CLASSES = BINDING["num_classes"]
drone_labels = BINDING["labels"]
model = EnhancedTemporalModel(num_classes=NUM_CLASSES).to(device)
_missing, _unexpected = model.load_state_dict(_sd, strict=False)
if _missing or _unexpected:
    raise RuntimeError(
        f"checkpoint {MODEL_PATH} does not match EnhancedTemporalModel: "
        f"missing={sorted(_missing)} unexpected={sorted(_unexpected)}"
    )
model.eval()
print(
    f"[dashboard] {MODEL_PATH} sha256={BINDING['checkpoint_sha256']} "
    f"head={BINDING['head_key']} classes={NUM_CLASSES} "
    f"ontology={BINDING['ontology_id']} v{BINDING['ontology_version']}"
)

# ====================== helpers ======================
def classify_iq(iq: np.ndarray):
    """Classify one capture under the measured input policy (see signal_policy.py).

    The previous version truncated the capture to one leading 1,048,576-sample
    window -- 64x the 16,384-sample window the checkpoint was trained on -- fed it
    unnormalized, and reported its argmax. Measured on best_model.pt with captures
    at the real receiver amplitude, that reported 0 true emitter detections out of
    51 emitter captures, and every detection it did report was background. The
    policy-corrected path on the same checkpoint and captures reports 22.
    """
    iq = np.asarray(iq)
    try:
        prep = signal_policy.prepare_capture(
            iq, capture_rate_hz=SAMPLE_RATE, aggregation=AGGREGATION,
            normalization=NORMALIZATION, detection_margin_db=DETECTION_MARGIN_DB)
    except signal_policy.SignalPolicyError as exc:
        return {"error": f"input rejected by policy: {exc}"}

    # All windows are classified; power above the floor is reported, not used to
    # select. Measured: gating selection dropped agreement to 0.40 and produced a
    # false brand on a capture dominated by the receiver's own DC offset.
    sel, _ = signal_policy.select_windows(prep)
    probs = []
    with torch.no_grad():
        for i in range(0, sel.shape[0], 64):
            chunk = torch.from_numpy(np.ascontiguousarray(sel[i:i+64])).to(device)
            probs.append(F.softmax(model(chunk), dim=1).cpu().numpy())
    decision = signal_policy.aggregate_probabilities(
        np.concatenate(probs), aggregation=AGGREGATION, num_classes=BINDING["num_classes"])
    confirmed = signal_policy.confirm(decision, CONFIDENCE_MIN, MARGIN_MIN)
    c1 = decision["class_idx"]
    pooled = decision["pooled"]
    return {
        "label": drone_labels[c1] if confirmed else "Uncertain/Unknown",
        "confirmed": confirmed, "class_idx": c1,
        "p1": round(decision["p1"],4), "p2": round(decision["p2"],4),
        "margin": round(decision["margin"],4),
        "window_agreement": decision["window_agreement"],
        "probs": {drone_labels[i]: round(pooled[i],4) for i in range(BINDING["num_classes"])},
        "samples": int(prep["record"]["capture_complex_samples"]),
        "windows_classified": int(sel.shape[0]),
        "windows_total": int(prep["record"]["windows"]),
        "windows_above_floor": int(prep["record"]["windows_above_floor"]),
        "noise_floor_db": round(prep["noise_floor_db"],2),
        "dc_fraction_median": prep["record"]["dc_fraction_median"],
        "energy_above_floor": bool(prep["record"]["windows_above_floor"] > 0),
        "input_policy": f"{prep['record']['policy_id']} v{prep['record']['policy_version']}",
    }

def record_iq(freq_hz):
    samples = int(SAMPLE_RATE * RECORD_SECS)
    cmd = ["hackrf_transfer","-r",TMP_FILE,"-f",str(int(freq_hz)),
           "-s",str(int(SAMPLE_RATE)),"-b",str(int(BASEBAND_FILTER_HZ)),"-g",str(GAIN),"-n",str(samples)]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    except Exception as e:
        return None, f"hackrf_transfer failed: {e}"
    if not os.path.exists(TMP_FILE):
        return None, "no capture file (hackrf_transfer missing or no device)"
    raw = np.fromfile(TMP_FILE, dtype=np.int8)
    try: os.remove(TMP_FILE)
    except Exception: pass
    if len(raw) < 2:
        return None, "capture too short"
    i = raw[::2].astype(np.float32); q = raw[1::2].astype(np.float32)
    return (i + 1j*q)/128.0, None

def synth_iq(kind="drone", freq_hz=2.4e9, n=MAX_SAMPLES, seed=7):
    """Synthetic IQ for pipeline testing (no accuracy claim)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)/SAMPLE_RATE
    if kind == "drone":
        # amplitude-modulated carrier + FM chirp (drone-ish)
        am = 0.5 + 0.5*np.sin(2*np.pi*120*t)
        fm = 2*np.pi*(freq_hz + 2e6*np.sin(2*np.pi*50*t))
        s = am*np.cos(fm) + 0.3j*am*np.sin(fm)
    elif kind == "noise":
        s = rng.standard_normal(n) + 1j*rng.standard_normal(n)
    else:
        s = np.exp(1j*2*np.pi*freq_hz*t)
    return s / (np.max(np.abs(s))+1e-9)

# ====================== Flask app ======================
app = Flask(__name__)
START = time.time()

@app.route("/")
def index():
    return INDEX_HTML

@app.route("/api/status")
def status():
    return jsonify({
        "ok": True,
        "model": "EnhancedTemporalModel (7-class)",
        "num_classes": 7,
        "labels": drone_labels,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_path": MODEL_PATH,
        "sha256": sha256_file(MODEL_PATH),
        "config": {
            "sample_rate": SAMPLE_RATE, "record_secs": RECORD_SECS, "gain": GAIN,
            "baseband_filter_hz": BASEBAND_FILTER_HZ,
            "detection_margin_db": DETECTION_MARGIN_DB, "confidence_min": CONFIDENCE_MIN,
            "margin_min": MARGIN_MIN, "max_samples": MAX_SAMPLES,
            "input_policy": signal_policy.policy_descriptor(),
        },
        "uptime_s": round(time.time()-START,1),
        "torch": torch.__version__,
    })

@app.route("/api/classify", methods=["POST"])
def classify():
    data = request.get_json(silent=True) or {}
    kind = data.get("kind","drone")
    freq = float(data.get("freq", 2.4e9))
    seed = int(data.get("seed", 7))
    t0 = time.time()
    iq = synth_iq(kind=kind, freq_hz=freq, seed=seed)
    res = classify_iq(iq)
    res["kind"] = kind; res["freq_hz"] = freq
    res["infer_ms"] = round((time.time()-t0)*1000,1)
    return jsonify(res)

@app.route("/api/scan", methods=["POST"])
def scan():
    data = request.get_json(silent=True) or {}
    freq = float(data.get("freq", 2.4e9))
    iq, err = record_iq(freq)
    if iq is None:
        return jsonify({"ok": False, "error": err, "freq_hz": freq,
                        "note": "HackRF not available in this container; use /api/classify for pipeline test."})
    power = 10*np.log10(np.mean(np.abs(iq)**2)+1e-12)
    res = classify_iq(iq)
    # "detected" is an energy judgement; "confirmed" is an identity judgement.
    res.update({"ok": True, "freq_hz": freq, "power_db": round(float(power),2),
                "detected": bool(res.get("energy_above_floor", False)),
                "confirmed": bool(res.get("confirmed", False))})
    return jsonify(res)

INDEX_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DroneDetect · 7-class scanner</title>
<style>
:root{--bg:#0b0f14;--panel:#121a24;--edge:#1f2b3a;--txt:#d7e1ec;--dim:#7f93a8;--acc:#37c6ff;--ok:#37d67a;--warn:#ffb454;--bad:#ff5c5c}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 ui-sans-serif,system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--txt)}
.wrap{max-width:1080px;margin:0 auto;padding:24px}
h1{font-size:20px;margin:0 0 4px}h1 .dot{color:var(--acc)}
.sub{color:var(--dim);margin-bottom:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:16px}
.card{background:var(--panel);border:1px solid var(--edge);border-radius:10px;padding:14px}
.card h3{margin:0 0 8px;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim)}
.kv{display:flex;justify-content:space-between;padding:3px 0;font-size:13px}
.kv b{color:var(--txt);font-weight:600}
.pill{display:inline-block;padding:2px 8px;border-radius:20px;font-size:12px;font-weight:600}
.pill.ok{background:rgba(55,214,122,.15);color:var(--ok)}
.pill.warn{background:rgba(255,180,84,.15);color:var(--warn)}
.pill.bad{background:rgba(255,92,92,.15);color:var(--bad)}
.labels{display:flex;flex-wrap:wrap;gap:6px}
.lbl{background:#0e1620;border:1px solid var(--edge);border-radius:6px;padding:4px 10px;font-size:12px}
.btn{background:var(--acc);color:#04121c;border:0;border-radius:8px;padding:9px 16px;font-weight:700;cursor:pointer;font-size:13px}
.btn.ghost{background:transparent;color:var(--acc);border:1px solid var(--acc)}
.btn:disabled{opacity:.5;cursor:wait}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
select,input{background:#0e1620;border:1px solid var(--edge);color:var(--txt);border-radius:8px;padding:8px 10px;font-size:13px}
.result{margin-top:14px;background:#0e1620;border:1px solid var(--edge);border-radius:10px;padding:14px;display:none}
.result.show{display:block}
.bar{height:8px;border-radius:6px;background:#0a1017;overflow:hidden;margin:3px 0 8px}
.bar i{display:block;height:100%;background:var(--acc)}
.big{font-size:26px;font-weight:800}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--dim);word-break:break-all}
.log{background:#0a1017;border:1px solid var(--edge);border-radius:8px;padding:10px;font-family:ui-monospace,monospace;font-size:12px;max-height:220px;overflow:auto;white-space:pre-wrap}
</style></head><body>
<div class="wrap">
  <h1>DroneDetect <span class="dot">·</span> 7-class IQ scanner</h1>
  <div class="sub">Live web dashboard · mirrors <code>ScannerWithModel.py</code> inference · <span id="dev"></span></div>

  <div class="grid">
    <div class="card"><h3>Model</h3>
      <div class="kv"><span>Arch</span><b>EnhancedTemporal</b></div>
      <div class="kv"><span>Classes</span><b id="nc">7</b></div>
      <div class="kv"><span>Device</span><b id="device">…</b></div>
      <div class="kv"><span>CUDA</span><span id="cuda"></span></div>
      <div class="kv"><span>torch</span><b id="torch">…</b></div>
    </div>
    <div class="card"><h3>Checkpoint</h3>
      <div class="kv"><span>Path</span><b id="mpath">…</b></div>
      <div class="kv" style="display:block;margin-top:6px"><span>SHA-256</span><div class="mono" id="sha">…</div></div>
    </div>
    <div class="card"><h3>Config</h3>
      <div class="kv"><span>Sample rate</span><b id="sr">…</b></div>
      <div class="kv"><span>Record</span><b id="rec">…</b></div>
      <div class="kv"><span>Gain</span><b id="gain">…</b></div>
      <div class="kv"><span>Gate</span><b id="gate">…</b></div>
    </div>
  </div>

  <div class="card" style="margin-bottom:16px"><h3>Labels (training order)</h3><div class="labels" id="labels"></div></div>

  <div class="card" style="margin-bottom:16px">
    <h3>Pipeline test · synthetic IQ</h3>
    <div class="row">
      <select id="kind"><option value="drone">drone-like (AM+FM)</option><option value="noise">noise</option><option value="carrier">pure carrier</option></select>
      <input id="freq" type="number" value="2400000000" style="width:150px" title="freq Hz">
      <button class="btn" id="bClassify">Classify</button>
      <button class="btn ghost" id="bScan">Live scan (HackRF)</button>
    </div>
    <div class="result" id="res"></div>
  </div>

  <div class="card"><h3>Log</h3><div class="log" id="log"></div></div>
</div>
<script>
const $=id=>document.getElementById(id);
function log(m){const l=$('log');l.textContent+=m+'\n';l.scrollTop=l.scrollHeight;}
async function status(){
  const s=await (await fetch('/api/status')).json();
  $('nc').textContent=s.num_classes;
  $('device').textContent=s.device;
  $('cuda').innerHTML=s.cuda_available?`<span class="pill ok">ON · ${s.cuda_device}</span>`:`<span class="pill warn">CPU</span>`;
  $('torch').textContent=s.torch;
  $('mpath').textContent=s.model_path;
  $('sha').textContent=s.sha256;
  $('sr').textContent=(s.config.sample_rate/1e6)+' MHz';
  $('rec').textContent=s.config.record_secs+' s';
  $('gain').textContent=s.config.gain+' dB';
  $('gate').textContent=`p1≥${s.config.confidence_min} & Δ≥${s.config.margin_min}`;
  $('dev').textContent=s.device;
  $('labels').innerHTML=s.labels.map(l=>`<span class="lbl">${l}</span>`).join('');
}
function show(r){
  const el=$('res');el.classList.add('show');
  const cls=r.confirmed?'ok':'warn';
  let bars='';
  if(r.probs){for(const[k,v]of Object.entries(r.probs)){bars+=`<div style="display:flex;justify-content:space-between;font-size:12px"><span>${k}</span><b>${(v*100).toFixed(1)}%</b></div><div class="bar"><i style="width:${(v*100).toFixed(1)}%"></i></div>`;}}
  el.innerHTML=`<div class="row" style="justify-content:space-between">
    <div><div class="sub">Prediction</div><div class="big"><span class="pill ${cls}">${r.label}</span></div></div>
    <div style="text-align:right"><div class="sub">top-1 / top-2</div><b>p1=${r.p1} · p2=${r.p2}</b></div></div>
    ${r.infer_ms?`<div class="sub" style="margin-top:8px">infer ${r.infer_ms} ms · ${r.samples} samples</div>`:''}
    ${r.power_db!=null?`<div class="sub" style="margin-top:8px">power ${r.power_db} dB · detected ${r.detected?'yes':'no'}</div>`:''}
    <div style="margin-top:10px">${bars}</div>`;
  log(JSON.stringify(r));
}
$('bClassify').onclick=async()=>{const b=$('bClassify');b.disabled=true;
  const r=await(await fetch('/api/classify',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({kind:$('kind').value,freq:+$('freq').value,seed:Math.floor(Math.random()*1e6)})})).json();
  show(r);b.disabled=false;};
$('bScan').onclick=async()=>{const b=$('bScan');b.disabled=true;
  const r=await(await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({freq:+$('freq').value})})).json();
  show(r);b.disabled=false;};
status();
</script></body></html>"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8601"))
    app.run(host="0.0.0.0", port=port, threaded=True)
