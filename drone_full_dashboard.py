#!/usr/bin/env python3
"""
drone_full_dashboard.py — Full-featured live drone RF dashboard.
Waterfall + IQ constellation + continuous sweep + 7-class classification.
Mirrors ScannerWithModel.py inference pipeline exactly.
Serves dark web UI with SSE streaming.
"""
import os, io, json, time, hashlib, subprocess, threading, collections
from datetime import datetime, timezone
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F, torch.serialization as tser
from flask import Flask, jsonify, request, Response

# ====================== CONFIG ======================
# Captured at the rate the checkpoint was trained on. The training data is 14 MHz
# captures (signal_policy.py); sampling at 20 MHz made every 16,384-sample window
# cover 0.819 ms instead of the 1.170 ms the model had seen.
SAMPLE_RATE   = 14_000_000
RECORD_SECS   = 0.2
GAIN          = 20
BASEBAND_FILTER_HZ = SAMPLE_RATE   # complex filter of width B => centre +/- B/2
TMP_FILE      = "temp_iq_full.raw"
MODEL_PATH    = "best_model_v3.pt"
CONFIDENCE_MIN = 0.50
MARGIN_MIN     = 0.10

# THRESHOLD_DB = -50 was compared against a measured receiver noise floor of about
# -36 dB, so it passed 100.00% of windows and gated nothing at all. The gate is now
# relative to the floor of the capture being examined.
DETECTION_MARGIN_DB = 12.0
AGGREGATION    = "mean_prob"
NORMALIZATION  = "train_rms"

# One model input is one training-length window. 16,384 complex samples at 14 MHz.
MAX_SAMPLES    = 16384
WATERFALL_ROWS = 256
IQ_DISPLAY_N   = 4096

# Sweep range
SWEEP_START = 1e6
SWEEP_END   = 6e9
SWEEP_STEP  = 50e6

# Pin inference to a dedicated GPU (default GPU1) so we never contend with
# training on GPU0. CUDA_VISIBLE_DEVICES is set at launch to map this.
_gpu_idx = int(os.environ.get("DRONE_GPU", "1"))
device = torch.device(f"cuda:{_gpu_idx}" if torch.cuda.is_available() else "cpu")
from class_ontology import bind_checkpoint, labels as _ontology_labels  # canonical ontology: do not maintain a local label array
import signal_policy  # input half of the contract: rate, window length, amplitude, gate
drone_labels = _ontology_labels()

# ===================== MODEL =====================
class DroneCNN(nn.Module):
    """4-block CNN matching train_v3.py - Kaggle-trained 7-class drone classifier."""
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2,32,15,2,7),nn.BatchNorm1d(32),nn.ReLU(),
            nn.Conv1d(32,32,11,1,5),nn.BatchNorm1d(32),nn.ReLU(),
            nn.MaxPool1d(2),nn.Dropout(0.1),
            nn.Conv1d(32,64,11,2,5),nn.BatchNorm1d(64),nn.ReLU(),
            nn.Conv1d(64,64,7,1,3),nn.BatchNorm1d(64),nn.ReLU(),
            nn.MaxPool1d(2),nn.Dropout(0.15),
            nn.Conv1d(64,128,7,2,3),nn.BatchNorm1d(128),nn.ReLU(),
            nn.Conv1d(128,128,5,1,2),nn.BatchNorm1d(128),nn.ReLU(),
            nn.MaxPool1d(2),nn.Dropout(0.2),
            nn.Conv1d(128,256,5,2,2),nn.BatchNorm1d(256),nn.ReLU(),
            nn.Conv1d(256,256,3,1,1),nn.BatchNorm1d(256),nn.ReLU())
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.3),
            nn.Linear(128,num_classes))
    def forward(self,x):
        return self.classifier(self.pool(self.features(x)))

# Bind the checkpoint to the class ontology before trusting any label: a head
# whose width does not match the ontology is refused instead of guessed.
_sd = torch.load(MODEL_PATH, map_location=device, weights_only=True)
_declared = _sd if isinstance(_sd, dict) and not any(isinstance(v, torch.Tensor) for v in _sd.values()) else None
BINDING = bind_checkpoint(
    _sd,
    checkpoint_sha256=hashlib.sha256(open(MODEL_PATH, "rb").read()).hexdigest(),
    checkpoint_path=MODEL_PATH,
    declared=_declared,
)
NUM_CLASSES = BINDING["num_classes"]
drone_labels = BINDING["labels"]
model = DroneCNN(NUM_CLASSES).to(device)
model.load_state_dict(_sd, strict=True)
model.eval()
print(f"[full-dash] DroneCNN {NUM_CLASSES}-class loaded on {device} "
      f"ontology={BINDING['ontology_id']} v{BINDING['ontology_version']} "
      f"head={BINDING['head_key']} sha256={BINDING['checkpoint_sha256'][:24]}")

# ====================== CAPTURE ======================
def record_iq(freq_hz):
    n = int(SAMPLE_RATE * RECORD_SECS)
    cmd=["hackrf_transfer","-r",TMP_FILE,"-f",str(int(freq_hz)),
         "-s",str(int(SAMPLE_RATE)),"-b",str(int(BASEBAND_FILTER_HZ)),"-g",str(GAIN),"-n",str(n)]
    try:
        subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
    except Exception as e:
        return None, f"hackrf_transfer: {e}"
    if not os.path.exists(TMP_FILE): return None,"no capture file"
    raw=np.fromfile(TMP_FILE,dtype=np.int8)
    try: os.remove(TMP_FILE)
    except: pass
    if len(raw)<2: return None,"too short"
    i=raw[::2].astype(np.float32); q=raw[1::2].astype(np.float32)
    return (i+1j*q)/128.0, None

def classify_iq(iq):
    """Classify one capture under the measured input policy.

    The previous version truncated the capture to one leading MAX_SAMPLES window,
    fed it unnormalized, and reported its argmax. Measured on best_model_v3.pt with
    captures at the real receiver amplitude, that detected 0 of 51 real emitter
    captures. Resampling to the training rate, splitting into training-length
    windows, normalizing each to the training RMS and pooling the probabilities
    gives 0.883 accuracy, 0.824 emitter recall and 0 background false positives on
    the same captures and the same checkpoint. See signal_policy.py.
    """
    iq = np.asarray(iq)
    try:
        prep = signal_policy.prepare_capture(
            iq, capture_rate_hz=SAMPLE_RATE, aggregation=AGGREGATION,
            normalization=NORMALIZATION, detection_margin_db=DETECTION_MARGIN_DB)
    except signal_policy.SignalPolicyError as exc:
        return {"label": "REJECTED", "confirmed": False, "error": str(exc),
                "p1": 0, "p2": 0, "probs": {}}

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
        np.concatenate(probs), aggregation=AGGREGATION, num_classes=NUM_CLASSES)
    confirmed = signal_policy.confirm(decision, CONFIDENCE_MIN, MARGIN_MIN)
    c1 = decision["class_idx"]
    pooled = decision["pooled"]
    return {"label": drone_labels[c1] if confirmed else "Uncertain",
            "confirmed": confirmed, "class_idx": c1,
            "p1": round(decision["p1"], 4), "p2": round(decision["p2"], 4),
            "margin": round(decision["margin"], 4),
            "window_agreement": decision["window_agreement"],
            "probs": {drone_labels[i]: round(pooled[i], 4) for i in range(NUM_CLASSES)},
            "samples": int(prep["record"]["capture_complex_samples"]),
            "windows_classified": int(sel.shape[0]),
            "windows_total": int(prep["record"]["windows"]),
            "windows_above_floor": int(prep["record"]["windows_above_floor"]),
            "noise_floor_db": round(prep["noise_floor_db"], 2),
            "dc_fraction_median": prep["record"]["dc_fraction_median"],
            "energy_above_floor": bool(prep["record"]["windows_above_floor"] > 0),
            "input_policy": f"{prep['record']['policy_id']} v{prep['record']['policy_version']}"}

def compute_waterfall_row(iq, n_bins=128):
    """Full complex FFT of IQ -> log-scale row for waterfall.
    Complex IQ baseband needs a full complex FFT (not rfft) so negative-
    frequency content is preserved; fftshift centers the carrier."""
    n = min(len(iq), 8192)
    if n < 16: return np.zeros(n_bins, dtype=np.float32)
    spec = np.abs(np.fft.fftshift(np.fft.fft(iq[:n] * np.hanning(n))))
    spec = 20 * np.log10(spec + 1e-10)
    if len(spec) != n_bins:
        idx = np.linspace(0, len(spec)-1, n_bins)
        spec = np.interp(idx, np.arange(len(spec)), spec).astype(np.float32)
    return spec

# ====================== SWEEP ENGINE ======================
class SweepEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.waterfall = collections.deque(maxlen=WATERFALL_ROWS)
        self.iq_display = np.zeros(IQ_DISPLAY_N, dtype=np.complex64)
        self.current_freq = SWEEP_START
        self.last_result = None
        self.last_power = None
        self.last_time = None
        self.sweep_log = collections.deque(maxlen=500)
        self.running = True
        self._thread = None
        self._clients = 0
        self._cv = threading.Condition(self.lock)

    def start(self):
        if self._thread and self._thread.is_alive(): return
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("[sweep] engine started")

    def stop(self):
        self.running = False

    def _loop(self):
        freqs = list(np.arange(SWEEP_START, SWEEP_END+1, SWEEP_STEP))
        idx = 0
        while self.running:
            f = freqs[idx % len(freqs)]
            idx += 1
            t0 = time.time()
            iq, err = record_iq(f)
            if iq is None:
                with self.lock:
                    self.last_result = {"label":"ERROR","confirmed":False,"error":err}
                    self.last_power = None
                    self.last_time = datetime.now(timezone.utc).isoformat()
                    self.sweep_log.appendleft({"freq_mhz":f/1e6,"power":None,"label":"ERR","t":t0})
                continue
            power = 10*np.log10(np.mean(np.abs(iq)**2)+1e-12)
            res = classify_iq(iq)
            wf_row = compute_waterfall_row(iq)
            # IQ display: take evenly-spaced subset
            n = min(len(iq), IQ_DISPLAY_N)
            step = max(1, len(iq)//IQ_DISPLAY_N)
            iq_disp = iq[::step][:IQ_DISPLAY_N].astype(np.complex64)
            with self.lock:
                self.current_freq = f
                self.last_power = round(float(power),2)
                self.last_result = res
                self.last_time = datetime.now(timezone.utc).isoformat()
                self.waterfall.append(wf_row)
                self.iq_display = iq_disp
                self.sweep_log.appendleft({"freq_mhz":round(f/1e6,1),"power":round(float(power),2),
                                           "label":res["label"],"p1":res["p1"],"t":t0})
                self._cv.notify_all()
            elapsed = time.time()-t0
            if idx % 50 == 0:
                print(f"[sweep] ch {idx} @ {f/1e6:.0f} MHz  {power:.1f} dB  {res['label']}  [{elapsed:.2f}s]")

    def snapshot(self):
        with self.lock:
            return {
                "freq_mhz": round(self.current_freq/1e6,1),
                "power_db": self.last_power,
                "result": self.last_result,
                "time": self.last_time,
                "waterfall": list(self.waterfall),
                "iq": self.iq_display,
                "sweep_log": list(self.sweep_log)[:50],
                "rows": len(self.waterfall),
            }

engine = SweepEngine()
engine.start()

# ====================== FLASK ======================
app = Flask(__name__)
START = time.time()

@app.route("/")
def index():
    return INDEX_HTML

@app.route("/api/status")
def status():
    return jsonify({
        "ok":True,"model":"DroneCNN(%d)"%NUM_CLASSES,"labels":drone_labels,"ontology":BINDING["ontology_id"],
        "device":str(device),"cuda":torch.cuda.is_available(),
        "cuda_dev":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch":torch.__version__,"uptime_s":round(time.time()-START,1),
        "sweep":{"start_mhz":SWEEP_START/1e6,"end_mhz":SWEEP_END/1e6,"step_mhz":SWEEP_STEP/1e6},
        "config":{"sample_rate":SAMPLE_RATE,"record_secs":RECORD_SECS,"gain":GAIN,
                  "baseband_filter_hz":BASEBAND_FILTER_HZ,
                  "detection_margin_db":DETECTION_MARGIN_DB,
                  "confidence_min":CONFIDENCE_MIN,"margin_min":MARGIN_MIN,
                  "input_policy":signal_policy.policy_descriptor()},
    })

@app.route("/api/snapshot")
def snapshot():
    s = engine.snapshot()
    # convert numpy for JSON
    s["waterfall"] = [[round(float(x),1) for x in row] for row in s["waterfall"]]
    iq = s["iq"]
    s["iq_re"] = [round(float(x),4) for x in iq.real]
    s["iq_im"] = [round(float(x),4) for x in iq.imag]
    del s["iq"]
    return jsonify(s)

@app.route("/api/stream")
def stream():
    """SSE stream: sends snapshot every ~1s."""
    def gen():
        while True:
            s = engine.snapshot()
            s["waterfall"] = [[round(float(x),1) for x in row] for row in s["waterfall"]]
            iq = s["iq"]
            s["iq_re"] = [round(float(x),4) for x in iq.real]
            s["iq_im"] = [round(float(x),4) for x in iq.imag]
            del s["iq"]
            yield f"data: {json.dumps(s)}\n\n"
            time.sleep(1.0)
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

@app.route("/api/scan", methods=["POST"])
def scan():
    data = request.get_json(silent=True) or {}
    freq = float(data.get("freq", 2.4e9))
    iq, err = record_iq(freq)
    if iq is None:
        return jsonify({"ok":False,"error":err,"freq_hz":freq})
    power = 10*np.log10(np.mean(np.abs(iq)**2)+1e-12)
    res = classify_iq(iq)
    # "detected" is an energy judgement; "confirmed" is an identity judgement.
    # Collapsing the two is half of why 4,235 log lines read as detections; the other
    # half was a label array naming index 4 "Taranis" instead of "Noise".
    res.update({"ok":True,"freq_hz":freq,"power_db":round(float(power),2),
                "detected":bool(res.get("energy_above_floor",False)),
                "confirmed":bool(res.get("confirmed",False))})
    return jsonify(res)

@app.route("/api/classify", methods=["POST"])
def classify():
    data = request.get_json(silent=True) or {}
    kind = data.get("kind","drone"); freq=float(data.get("freq",2.4e9)); seed=int(data.get("seed",7))
    rng=np.random.default_rng(seed); t=np.arange(MAX_SAMPLES)/SAMPLE_RATE
    if kind=="drone":
        am=0.5+0.5*np.sin(2*np.pi*120*t); fm=2*np.pi*(freq+2e6*np.sin(2*np.pi*50*t))
        s=am*np.cos(fm)+0.3j*am*np.sin(fm)
    elif kind=="noise":
        s=rng.standard_normal(MAX_SAMPLES)+1j*rng.standard_normal(MAX_SAMPLES)
    else:
        s=np.exp(1j*2*np.pi*freq*t)
    s=s/(np.max(np.abs(s))+1e-9)
    t0=time.time(); res=classify_iq(s)
    res["kind"]=kind;res["freq_hz"]=freq;res["infer_ms"]=round((time.time()-t0)*1000,1)
    return jsonify(res)

# ====================== HTML ======================
INDEX_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DroneDetect · Live RF Scanner</title>
<style>
:root{--bg:#080c12;--panel:#0f1620;--edge:#1a2535;--txt:#c8d6e5;--dim:#5a7a9a;--acc:#00d4ff;--ok:#00e676;--warn:#ffab40;--bad:#ff5252}
*{box-sizing:border-box}body{margin:0;font:13px/1.5 ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--txt)}
.wrap{max-width:1400px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0 0 2px;display:flex;align-items:center;gap:8px}
h1 .dot{width:10px;height:10px;border-radius:50%;background:var(--ok);display:inline-block;animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.sub{color:var(--dim);margin-bottom:14px;font-size:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px}
.grid3{display:grid;grid-template-columns:2fr 1fr;gap:12px;margin-bottom:12px}
.card{background:var(--panel);border:1px solid var(--edge);border-radius:10px;padding:12px;overflow:hidden}
.card h3{margin:0 0 8px;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim)}
canvas{width:100%;border-radius:6px;display:block}
.kv{display:flex;justify-content:space-between;padding:2px 0;font-size:12px}
.kv b{font-weight:600}
.pill{display:inline-block;padding:2px 10px;border-radius:20px;font-size:12px;font-weight:700}
.pill.ok{background:rgba(0,230,118,.15);color:var(--ok)}
.pill.warn{background:rgba(255,171,64,.15);color:var(--warn)}
.pill.bad{background:rgba(255,82,82,.15);color:var(--bad)}
.pill.info{background:rgba(0,212,255,.15);color:var(--acc)}
.big{font-size:22px;font-weight:800}
.bar{height:6px;border-radius:4px;background:#0a1017;overflow:hidden;margin:2px 0 6px}
.bar i{display:block;height:100%;background:var(--acc);transition:width .3s}
.log{background:#0a1017;border:1px solid var(--edge);border-radius:8px;padding:8px;font-family:ui-monospace,monospace;font-size:11px;max-height:180px;overflow:auto;white-space:pre-wrap}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.mono{font-family:ui-monospace,monospace;font-size:11px;color:var(--dim);word-break:break-all}
.badge{display:inline-block;padding:1px 6px;border-radius:4px;font-size:10px;font-weight:700;margin-left:4px}
.badge.live{background:rgba(0,230,118,.2);color:var(--ok)}
.badge.err{background:rgba(255,82,82,.2);color:var(--bad)}
</style></head><body>
<div class="wrap">
  <h1><span class="dot" id="liveDot"></span> DroneDetect · Live RF Scanner <span class="badge live" id="liveBadge">LIVE</span></h1>
  <div class="sub">Continuous sweep <span id="sweepRange"></span> · 7-class drone/RC classifier · <span id="dev"></span></div>

  <div class="grid3">
    <div class="card"><h3>Waterfall · Power Spectral Density (dBfs)</h3>
      <canvas id="waterfall" height="320"></canvas>
    </div>
    <div>
      <div class="card" style="margin-bottom:12px"><h3>Current Signal</h3>
        <div class="kv"><span>Freq</span><b id="curFreq">—</b></div>
        <div class="kv"><span>Power</span><b id="curPower">—</b></div>
        <div class="kv"><span>Time</span><b id="curTime">—</b></div>
        <div style="margin-top:8px"><span class="pill info" id="curLabel">—</span></div>
        <div class="kv" style="margin-top:6px"><span>Confidence</span><b id="curConf">—</b></div>
      </div>
      <div class="card"><h3>Class Probabilities</h3><div id="probBars"></div></div>
    </div>
  </div>

  <div class="grid">
    <div class="card"><h3>IQ Constellation</h3>
      <canvas id="iqCanvas" height="280"></canvas>
    </div>
    <div class="card"><h3>Sweep Log</h3><div class="log" id="sweepLog"></div></div>
  </div>

  <div class="grid">
    <div class="card"><h3>Model</h3>
      <div class="kv"><span>Arch</span><b>EnhancedTemporalModel</b></div>
      <div class="kv"><span>Classes</span><b id="nc">7</b></div>
      <div class="kv"><span>Device</span><b id="device">…</b></div>
      <div class="kv"><span>CUDA</span><span id="cuda"></span></div>
      <div class="kv"><span>torch</span><b id="torch">…</b></div>
    </div>
    <div class="card"><h3>Config</h3>
      <div class="kv"><span>Sample rate</span><b id="sr">…</b></div>
      <div class="kv"><span>Record</span><b id="rec">…</b></div>
      <div class="kv"><span>Gain</span><b id="gain">…</b></div>
      <div class="kv"><span>Gate</span><b id="gate">…</b></div>
      <div class="kv"><span>Uptime</span><b id="uptime">…</b></div>
    </div>
  </div>
</div>

<script>
const $=id=>document.getElementById(id);
const wfCanvas=$('waterfall'), iqCanvas=$('iqCanvas');
const wfCtx=wfCanvas.getContext('2d'), iqCtx=iqCanvas.getContext('2d');
let wfData=[]; // array of rows, newest last

function resizeCanvas(c){
  const r=c.parentElement.getBoundingClientRect();
  c.width=r.width-24; c.height=parseInt(c.getAttribute('height'));
}
window.addEventListener('resize',()=>{resizeCanvas(wfCanvas);resizeCanvas(iqCanvas);});
resizeCanvas(wfCanvas);resizeCanvas(iqCanvas);

// Jet-like colormap
function colormap(v){ // v in [0,1]
  if(v<0.25) return `rgb(0,${Math.floor(v*4*255)},${Math.floor((0.25-v)*4*255)})`;
  if(v<0.5)  return `rgb(0,255,${Math.floor((0.5-v)*4*255)})`;
  if(v<0.75) return `rgb(${Math.floor((v-0.5)*4*255)},255,0)`;
  return `rgb(255,${Math.floor((1-v)*4*255)},0)`;
}

function drawWaterfall(rows){
  const W=wfCanvas.width, H=wfCanvas.height;
  wfCtx.fillStyle='#080c12'; wfCtx.fillRect(0,0,W,H);
  if(!rows||rows.length===0) return;
  const nBins=rows[0].length;
  const allVals=rows.flat();
  const vmin=Math.min(...allVals), vmax=Math.max(...allVals);
  const range=Math.max(vmax-vmin,1);
  const rowH=H/rows.length;
  const colW=W/nBins;
  for(let r=0;r<rows.length;r++){
    for(let c=0;c<nBins;c++){
      const v=(rows[r][c]-vmin)/range;
      wfCtx.fillStyle=colormap(Math.max(0,Math.min(1,v)));
      wfCtx.fillRect(c*colW, H-(r+1)*rowH, colW+0.5, rowH+0.5);
    }
  }
  // freq axis labels
  wfCtx.fillStyle='#5a7a9a'; wfCtx.font='10px monospace';
  wfCtx.fillText('2300 MHz',4,H-4);
  wfCtx.fillText('2500 MHz',W-60,H-4);
}

function drawIQ(re,im){
  const W=iqCanvas.width, H=iqCanvas.height;
  iqCtx.fillStyle='#080c12'; iqCtx.fillRect(0,0,W,H);
  if(!re||re.length===0) return;
  const maxV=Math.max(...re.map(Math.abs),...im.map(Math.abs),1e-6);
  const cx=W/2, cy=H/2, scale=Math.min(W,H)*0.42/maxV;
  // axes
  iqCtx.strokeStyle='#1a2535'; iqCtx.lineWidth=1;
  iqCtx.beginPath();iqCtx.moveTo(0,cy);iqCtx.lineTo(W,cy);iqCtx.stroke();
  iqCtx.beginPath();iqCtx.moveTo(cx,0);iqCtx.lineTo(cx,H);iqCtx.stroke();
  // points
  const step=Math.max(1,Math.floor(re.length/2000));
  for(let i=0;i<re.length;i+=step){
    const x=cx+re[i]*scale, y=cy-im[i]*scale;
    if(x<0||x>W||y<0||y>H) continue;
    const alpha=0.3+0.7*(Math.abs(re[i])+Math.abs(im[i]))/(2*maxV);
    iqCtx.fillStyle=`rgba(0,212,255,${alpha.toFixed(2)})`;
    iqCtx.fillRect(x-1,y-1,2,2);
  }
  iqCtx.fillStyle='#5a7a9a'; iqCtx.font='10px monospace';
  iqCtx.fillText('I →',W-30,cy-6);
  iqCtx.fillText('Q ↑',cx+6,12);
}

function updateProbs(probs){
  if(!probs) return;
  const el=$('probBars');
  el.innerHTML=Object.entries(probs).map(([k,v])=>
    `<div style="display:flex;justify-content:space-between;font-size:11px"><span>${k}</span><b>${(v*100).toFixed(1)}%</b></div>
     <div class="bar"><i style="width:${(v*100).toFixed(1)}%;background:${v>0.5?'var(--ok)':'var(--acc)'}"></i></div>`
  ).join('');
}

function updateLog(log){
  if(!log) return;
  const el=$('sweepLog');
  el.textContent=log.map(e=>
    `${e.freq_mhz} MHz  ${e.power!=null?e.power+' dB':'ERR'}  ${e.label}  p1=${e.p1||0}`
  ).join('\n');
  el.scrollTop=0;
}

async function loadStatus(){
  const s=await(await fetch('/api/status')).json();
  $('nc').textContent=s.num_classes||7;
  $('device').textContent=s.device;
  $('cuda').innerHTML=s.cuda?`<span class="pill ok">ON · ${s.cuda_dev}</span>`:`<span class="pill warn">CPU</span>`;
  $('torch').textContent=s.torch;
  $('sr').textContent=(s.config.sample_rate/1e6)+' MHz';
  $('rec').textContent=s.config.record_secs+' s';
  $('gain').textContent=s.config.gain+' dB';
  $('gate').textContent=`p1≥${s.config.confidence_min} & Δ≥${s.config.margin_min}`;
  $('dev').textContent=s.device;
  $('sweepRange').textContent=`${s.sweep.start_mhz}-${s.sweep.end_mhz} MHz, ${s.sweep.step_mhz} MHz step`;
}

async function poll(){
  try{
    const s=await(await fetch('/api/snapshot')).json();
    $('curFreq').textContent=s.freq_mhz+' MHz';
    $('curPower').textContent=s.power_db!=null?s.power_db+' dBfs':'—';
    $('curTime').textContent=s.time?s.time.slice(11,19):'—';
    if(s.result){
      const cls=s.result.confirmed?'ok':'warn';
      $('curLabel').className='pill '+cls;
      $('curLabel').textContent=s.result.label;
      $('curConf').textContent=s.result.p1!=null?(s.result.p1*100).toFixed(1)+'%':'—';
      updateProbs(s.result.probs);
    }
    drawWaterfall(s.waterfall);
    drawIQ(s.iq_re,s.iq_im);
    updateLog(s.sweep_log);
    $('liveDot').style.background='var(--ok)';
    $('liveBadge').className='badge live';
    $('liveBadge').textContent='LIVE';
  }catch(e){
    $('liveDot').style.background='var(--bad)';
    $('liveBadge').className='badge err';
    $('liveBadge').textContent='OFFLINE';
  }
}

loadStatus();
poll();
setInterval(poll,1500);
setInterval(()=>{
  fetch('/api/status').then(r=>r.json()).then(s=>{
    $('uptime').textContent=Math.floor(s.uptime_s/60)+'m '+Math.floor(s.uptime_s%60)+'s';
  });
},5000);
</script></body></html>"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8601"))
    print(f"[full-dash] starting on 0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, threaded=True)
