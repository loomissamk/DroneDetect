#!/usr/bin/env python3
"""Sweep 2.4 GHz ISM band via the running dashboard API, classify, save PNG to ~/Downloads."""
import json
import time
import urllib.request
import urllib.error

FREQS_MHZ = [2312, 2347, 2402, 2412, 2422, 2432, 2437, 2442, 2452, 2462, 2472, 2484]
BASE = "http://127.0.0.1:8601"
OUT_PNG = "/home/bat/Downloads/drone_sweep_live.png"
OUT_JSON = "/home/bat/Downloads/drone_sweep_live.json"

results = []
for f_mhz in FREQS_MHZ:
    f_hz = f_mhz * 1e6
    payload = json.dumps({"freq": f_hz}).encode()
    req = urllib.request.Request(f"{BASE}/api/scan", data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
    except urllib.error.URLError as e:
        print(f"{f_mhz} MHz  ERROR: {e}")
        results.append({"freq_mhz": f_mhz, "power_db": None, "label": "error", "confidence": 0.0})
        continue
    elapsed = time.time() - t0
    power = data.get("power_db")
    label = data.get("label", "?")
    conf = float(data.get("confidence", 0.0))
    ok = data.get("ok", False)
    print(f"{f_mhz} MHz  {power if power is not None else 'N/A':>7} dB  -> {label} ({conf:.2f})  [{elapsed:.1f}s]  ok={ok}")
    results.append({"freq_mhz": f_mhz, "power_db": power, "label": label, "confidence": round(conf, 3), "ok": ok})

with open(OUT_JSON, "w") as fh:
    json.dump(results, fh, indent=2)

# --- Plot ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

freqs = [r["freq_mhz"] for r in results]
powers = [r["power_db"] if r["power_db"] is not None else -120 for r in results]
labels = [r["label"] for r in results]
confs = [r["confidence"] for r in results]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2, 1]})
fig.patch.set_facecolor("#0b0f14")
for ax in (ax1, ax2):
    ax.set_facecolor("#121a24")
    ax.tick_params(colors="#7f93a8")
    for spine in ax.spines.values():
        spine.set_color("#1f2b3a")

ax1.plot(freqs, powers, "o-", color="#37c6ff", linewidth=2, markersize=6)
ax1.fill_between(freqs, powers, min(powers) - 5, alpha=0.15, color="#37c6ff")
ax1.set_ylabel("Power (dB)", color="#d7e1ec")
ax1.set_title("HackRF 2.4 GHz ISM Band Sweep — DroneDetect Live Scan", color="#d7e1ec", fontsize=14, fontweight="bold")
ax1.grid(True, alpha=0.15, color="#1f2b3a")
for i, (f, p, l, c) in enumerate(zip(freqs, powers, labels, confs)):
    if l != "Noise" and c > 0.5:
        ax1.annotate(f"{l}\n{c:.0%}", (f, p), textcoords="offset points", xytext=(0, 12),
                     ha="center", color="#37d67a", fontsize=9, fontweight="bold")

colors = {"Noise": "#7f93a8", "DJI": "#37d67a", "FutabaT14": "#ffb454", "FutabaT7": "#ffb454",
          "Graupner": "#ff5c5c", "Taranis": "#c792ea", "Turnigy": "#82aaff"}
bars = ax2.bar(freqs, confs, color=[colors.get(l, "#37c6ff") for l in labels], alpha=0.85, width=18)
ax2.set_ylabel("Confidence", color="#d7e1ec")
ax2.set_xlabel("Frequency (MHz)", color="#d7e1ec")
ax2.set_ylim(0, 1.05)
ax2.grid(True, alpha=0.15, color="#1f2b3a", axis="y")
for bar, c in zip(bars, confs):
    if c > 0.05:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{c:.0%}",
                 ha="center", va="bottom", color="#d7e1ec", fontsize=8)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
print(f"\nPNG saved to {OUT_PNG}")
print(f"JSON saved to {OUT_JSON}")
