#!/usr/bin/env python3
"""Continuous automated sweep 2300-2500 MHz, 2 MHz steps, real HackRF capture per channel."""
import json, subprocess, time, struct
import numpy as np

FREQ_START = 2300e6
FREQ_END   = 2500e6
STEP       = 2e6
SAMPLE_RATE = 20_000_000
GAIN       = 20
SAMPLES    = 200_000  # 10 ms per channel
TMP        = "/tmp/sweep_ch.iq"
OUT_PNG    = "/home/bat/Downloads/drone_sweep_continuous.png"
OUT_JSON   = "/home/bat/Downloads/drone_sweep_continuous.json"

freqs = []
powers = []
t0 = time.time()
f = FREQ_START
while f <= FREQ_END:
    freqs.append(f)
    try:
        subprocess.run(
            ["hackrf_transfer", "-r", TMP, "-f", str(int(f)),
             "-s", str(SAMPLE_RATE), "-g", str(GAIN), "-n", str(SAMPLES)],
            capture_output=True, timeout=10, check=True
        )
        raw = np.fromfile(TMP, dtype=np.uint8).astype(np.int16)
        iq = raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)
        pwr = 10 * np.log10(np.mean(np.abs(iq)**2) + 1e-12)
        powers.append(round(float(pwr), 2))
    except Exception as e:
        powers.append(None)
    f += STEP

elapsed = time.time() - t0
print(f"Sweep complete: {len(freqs)} channels, {elapsed:.1f}s total")

with open(OUT_JSON, "w") as fh:
    json.dump({"freqs_mhz": [x/1e6 for x in freqs], "powers_db": powers, "elapsed_s": round(elapsed,1)}, fh, indent=2)

# Plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fm = [x/1e6 for x in freqs]
pv = [p if p is not None else -120 for p in powers]

fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor("#0b0f14")
ax.set_facecolor("#121a24")
ax.tick_params(colors="#7f93a8")
for s in ax.spines.values(): s.set_color("#1f2b3a")

ax.plot(fm, pv, color="#37c6ff", linewidth=1.2)
ax.fill_between(fm, pv, min(pv)-5, alpha=0.15, color="#37c6ff")
ax.set_xlabel("Frequency (MHz)", color="#d7e1ec")
ax.set_ylabel("Power (dBfs)", color="#d7e1ec")
ax.set_title(f"HackRF Continuous Sweep 2300-2500 MHz — {len(freqs)} ch, {elapsed:.1f}s", color="#d7e1ec", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.15, color="#1f2b3a")

# Mark peaks
peak_i = int(np.argmax(pv))
ax.axvline(fm[peak_i], color="#37d67a", linestyle="--", alpha=0.7)
ax.annotate(f"PEAK {fm[peak_i]:.0f} MHz\n{pv[peak_i]:.1f} dBfs",
            (fm[peak_i], pv[peak_i]), textcoords="offset points", xytext=(20, 10),
            color="#37d67a", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
print(f"PNG: {OUT_PNG}")
print(f"JSON: {OUT_JSON}")
print(f"Peak: {fm[peak_i]:.0f} MHz at {pv[peak_i]:.1f} dBfs")
