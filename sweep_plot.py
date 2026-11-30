#!/usr/bin/env python3
# sweep_plot.py  (self-contained; runs as __main__ so the checkpoint pickle resolves)
# Real HackRF One sweep across drone control bands (2.4 GHz + 5.8 GHz).
# Per center freq: capture IQ, power + spectrum, run 7-class DroneDetect model,
# then render a multi-panel PNG to /home/bat/Downloads.
import os, sys, json, time, subprocess
from datetime import datetime, timezone
import numpy as np

WORK = "/home/bat/DroneDetect-work"
os.chdir(WORK)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.serialization as tser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ====================== CONFIG (match ScannerWithModel.py) ======================
SAMPLE_RATE   = 20e6
RECORD_SECS   = 0.2
GAIN          = 20
THRESHOLD_DB  = -50
TMP_FILE      = "sweep_iq.raw"
MODEL_PATH    = "best_model.pt"
CONFIDENCE_MIN = 0.90
MARGIN_MIN     = 0.50
MAX_SAMPLES    = 1048576
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
drone_labels = ["DJI","FutabaT14","FutabaT7","Graupner","Taranis","Turnigy","Noise"]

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
    nn.TransformerEncoder, nn.TransformerEncoderLayer,
]
tser.add_safe_globals(ALLOWLIST)

def load_checkpoint(path, map_location):
    try:
        with tser.safe_globals(ALLOWLIST):
            obj = torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        with tser.safe_globals(ALLOWLIST):
            obj = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, dict) and any(isinstance(v, torch.Tensor) for v in obj.values()):
        m = EnhancedTemporalModel(num_classes=7).to(map_location)
        m.load_state_dict(obj, strict=True)
        return m
    raise RuntimeError("Checkpoint is neither a Module nor a state_dict.")

model = load_checkpoint(MODEL_PATH, device).to(device)
model.eval()
print(f"[sweep] Loaded 7-class checkpoint on {device}")

# ====================== helpers ======================
def capture(freq_hz):
    samples = int(SAMPLE_RATE * RECORD_SECS)
    cmd = ["hackrf_transfer","-r",TMP_FILE,"-f",str(int(freq_hz)),
           "-s",str(int(SAMPLE_RATE)),"-g",str(GAIN),"-n",str(samples)]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    except Exception as e:
        return None, f"hackrf_transfer failed: {e}"
    if not os.path.exists(TMP_FILE):
        return None, "no capture file"
    raw = np.fromfile(TMP_FILE, dtype=np.int8)
    try: os.remove(TMP_FILE)
    except Exception: pass
    if len(raw) < 2:
        return None, "capture too short"
    i = raw[::2].astype(np.float32); q = raw[1::2].astype(np.float32)
    return (i + 1j*q)/128.0, None

def classify_iq(iq):
    iq = np.asarray(iq)
    re = iq.real[:MAX_SAMPLES]; im = iq.imag[:MAX_SAMPLES]
    if re.size == 0 or im.size == 0:
        return {"error":"empty IQ"}
    tensor = torch.tensor(np.stack((re, im)), dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)
        topk_prob, topk_idx = torch.topk(probs, k=2, dim=1)
        p1 = float(topk_prob[0,0].item()); c1 = int(topk_idx[0,0].item())
        p2 = float(topk_prob[0,1].item())
    if p1 >= CONFIDENCE_MIN and (p1-p2) >= MARGIN_MIN:
        label = drone_labels[c1]; confirmed = True
    else:
        label = "Uncertain/Unknown"; confirmed = False
    return {"label":label,"confirmed":confirmed,"class_idx":c1,
            "p1":round(p1,4),"p2":round(p2,4),
            "probs":{drone_labels[i]:round(float(probs[0,i].item()),4) for i in range(7)}}

def spectrum_db(iq):
    n = len(iq)
    x = np.fft.fft(iq.astype(np.complex128) * np.hanning(n))
    x = x[:n//2 + 1]
    mag = 20*np.log10(np.abs(x) + 1e-12)
    bins = np.fft.fftfreq(n, d=1.0/SAMPLE_RATE)[:n//2 + 1]
    return bins, mag

# ====================== sweep ======================
FREQS_MHZ = [2400,2412,2424,2436,2448,2460,2472,2484,
             5725,5750,5775,5800,5825,5850,5875,5900]
results = []
print(f"[sweep] {len(FREQS_MHZ)} centers, {SAMPLE_RATE/1e6:.0f} MS/s, {RECORD_SECS}s, gain {GAIN} dB")
for f in FREQS_MHZ:
    freq_hz = f*1e6
    t0 = time.time()
    iq, err = capture(freq_hz)
    if iq is None:
        results.append({"freq_mhz":f,"error":err})
        print(f"  {f} MHz  ERR {err}"); continue
    power_db = float(10*np.log10(np.mean(np.abs(iq)**2)+1e-12))
    detected = bool(power_db > THRESHOLD_DB)
    cls = classify_iq(iq)
    bins, mag = spectrum_db(iq)
    results.append({"freq_mhz":f,"power_db":round(power_db,2),"detected":detected,
                    "label":cls.get("label"),"confirmed":cls.get("confirmed"),
                    "p1":cls.get("p1"),"p2":cls.get("p2"),"probs":cls.get("probs"),
                    "spectrum":{"bins":bins.tolist(),"mag":mag.tolist()},
                    "capture_ms":round((time.time()-t0)*1000,1)})
    print(f"  {f} MHz  P={power_db:7.2f} dB  det={detected}  -> {cls.get('label')} (p1={cls.get('p1')}, conf={cls.get('confirmed')})")

# ====================== render PNG ======================
ok = [r for r in results if "error" not in r]
ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
fig, axes = plt.subplots(3,1,figsize=(12,13),gridspec_kw={"height_ratios":[1.2,1.2,1.0]})
fig.suptitle("DroneDetect · HackRF One live sweep\n"
             f"2.4 GHz + 5.8 GHz ISM · {SAMPLE_RATE/1e6:.0f} MS/s · gain {GAIN} dB · {ts}",
             fontsize=14, fontweight="bold")

ax = axes[0]
xs=[r["freq_mhz"] for r in ok]; ys=[r["power_db"] for r in ok]
colors=["#37d67a" if r["detected"] else "#7f93a8" for r in ok]
ax.scatter(xs,ys,c=colors,s=70,zorder=3)
ax.axhline(THRESHOLD_DB,color="#ff5c5c",ls="--",lw=1.2,label=f"gate {THRESHOLD_DB} dB")
ax.set_ylabel("Mean power (dB)"); ax.set_xlabel("Center frequency (MHz)")
ax.set_title("Received power per center frequency (green = above gate)")
ax.legend(loc="upper right",fontsize=9); ax.grid(alpha=0.25)
if xs: ax.set_xlim(min(xs)-40,max(xs)+40)

ax = axes[1]
p1=[r.get("p1",0) for r in ok]; lab=[r.get("label","?") for r in ok]
c2=["#37c6ff" if r.get("confirmed") else "#ffb454" for r in ok]
ax.bar(xs,p1,color=c2,width=30)
ax.axhline(0.90,color="#37d67a",ls="--",lw=1.2,label="confirm ≥0.90")
ax.set_ylabel("Top-1 probability"); ax.set_xlabel("Center frequency (MHz)")
ax.set_title("Model top-1 confidence (blue = confirmed, amber = uncertain)")
ax.set_ylim(0,1.05); ax.legend(loc="upper right",fontsize=9); ax.grid(alpha=0.25,axis="y")
for x,l in zip(xs,lab):
    ax.text(x,0.02,l[:6],ha="center",va="bottom",fontsize=7,color="#d7e1ec",rotation=90)

ax = axes[2]
if ok:
    strongest=max(ok,key=lambda r:r["power_db"])
    bins=np.array(strongest["spectrum"]["bins"]); mag=np.array(strongest["spectrum"]["mag"])
    off_mhz=(bins-strongest["freq_mhz"]*1e6)/1e6
    ax.plot(off_mhz,mag,color="#37c6ff",lw=1.0)
    ax.fill_between(off_mhz,mag,mag.min(),color="#37c6ff",alpha=0.15)
    ax.set_title(f"FFT spectrum @ {strongest['freq_mhz']} MHz (P={strongest['power_db']} dB, {strongest['label']})")
    ax.set_xlabel("Offset from center (MHz)"); ax.set_ylabel("Magnitude (dB rel)"); ax.grid(alpha=0.25)
else:
    ax.text(0.5,0.5,"no captures",ha="center",va="center")

plt.tight_layout(rect=[0,0,1,0.96])
out="/home/bat/Downloads/drone_sweep.png"
plt.savefig(out,dpi=130,facecolor="#0b0f14")
print(f"\n[sweep] PNG -> {out}")
jout="/home/bat/Downloads/drone_sweep.json"
with open(jout,"w") as fh: json.dump({"ts":ts,"results":results},fh,indent=2)
print(f"[sweep] JSON -> {jout}")
