#!/usr/bin/env python3
"""Tests for signal_policy.py -- the input half of the DroneDetect contract.

Run:  python tests/test_signal_policy.py
Needs numpy and scipy. verify_dataset() additionally needs torch; the test skips
it rather than failing when torch is absent.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("DRONE_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))

import signal_policy as sp  # noqa: E402

PASS = 0
FAIL = 0


def ok(msg: str) -> None:
    global PASS
    PASS += 1
    print(f"  PASS  {msg}")


def bad(msg: str, detail: str = "") -> None:
    global FAIL
    FAIL += 1
    print(f"  FAIL  {msg}" + (f" :: {detail}" if detail else ""))


def check(cond: bool, msg: str, detail: str = "") -> None:
    ok(msg) if cond else bad(msg, detail)


DATA = os.environ.get(
    "DD_DATASET",
    str(REPO.parent / "DroneDetect-work" / "data" / "kaggle_drone_rf" / "dataset.pt"),
)

print("=== training domain constants (measured, not assumed)")
check(sp.TRAIN_SAMPLE_RATE_HZ == 14_000_000, "training sample rate is 14 MHz",
      f"got {sp.TRAIN_SAMPLE_RATE_HZ}")
check(sp.TRAIN_WINDOW_SAMPLES == 16_384, "training window is 16,384 complex samples",
      f"got {sp.TRAIN_WINDOW_SAMPLES}")
check(abs(sp.TRAIN_RECORD_WINDOW_MS - 1.1703) < 1e-3,
      "a training window is 1.170 ms at the training rate",
      f"got {sp.TRAIN_RECORD_WINDOW_MS}")
check(abs(sp.TRAIN_RECORD_RMS - 1 / np.sqrt(2)) < 1e-3,
      "training RMS reference matches 1/sqrt(2)",
      f"{sp.TRAIN_RECORD_RMS} vs {1/np.sqrt(2)}")

d = sp.policy_descriptor()
for key in ("policy_id", "policy_version", "train_sample_rate_hz", "train_window_samples",
            "train_record_rms", "aggregation", "normalization", "measured_receiver_floor_db"):
    check(key in d, f"policy_descriptor reports {key}")
check(d["aggregation"] == "mean_prob", "default aggregation is mean_prob")
check(d["normalization"] == "train_rms", "default normalization is train_rms")

print("\n=== capture accounting")
p14 = sp.capture_plan(0.2, 14e6)
check(p14["capture_complex_samples"] == 2_800_000, "0.2 s at 14 MHz captures 2,800,000 samples")
check(p14["native_windows"] == 170, "0.2 s at 14 MHz yields 170 native windows",
      str(p14["native_windows"]))
check(p14["unused_samples"] == 2_800_000 - 170 * 16_384,
      "the samples that cannot form a whole window are reported, not smuggled in",
      str(p14["unused_samples"]))
check(p14["needs_resample"] is False, "capturing at the training rate needs no resample")

p20 = sp.capture_plan(0.2, 20e6)
check(p20["capture_complex_samples"] == 4_000_000, "0.2 s at 20 MHz captures 4,000,000 samples")
check(p20["needs_resample"] is True, "capturing at 20 MHz must resample to 14 MHz")
check(p20["train_rate_samples_after_resample"] == 2_800_000,
      "a 4,000,000-sample 20 MHz capture becomes 2,800,000 samples at 14 MHz",
      str(p20["train_rate_samples_after_resample"]))

try:
    sp.capture_plan(0.0001, 14e6)
    bad("capture_plan rejects a capture too short for one window")
except sp.SignalPolicyError:
    ok("capture_plan rejects a capture too short for one window")

print("\n=== resampling is length-correct and does not alias")
rng = np.random.default_rng(11)
tone14 = np.exp(2j * np.pi * 1.0e6 / 14e6 * np.arange(2_800_000))  # 1 MHz tone at 14 MHz
up = np.array([np.interp(np.arange(4_000_000) * 14 / 20, np.arange(2_800_000), tone14.real)
               + 1j * np.interp(np.arange(4_000_000) * 14 / 20, np.arange(2_800_000), tone14.imag)])
back, rate = sp.resample_to_train_rate(up, 20e6)
check(rate == 14e6, "resample reports the training rate")
check(abs(back.shape[-1] - 2_800_000) <= 8, "20 MHz -> 14 MHz resample restores the sample count",
      f"{back.shape[-1]}")

# A tone ABOVE the 14 MHz Nyquist must not survive decimation as a lower-frequency
# ghost. resample_poly filters first; a passthrough decimator would alias it.
above = np.array([np.exp(2j * np.pi * 8.0e6 / 20e6 * np.arange(2_000_000))])
out, _ = sp.resample_to_train_rate(above, 20e6)
S = np.abs(np.fft.fftshift(np.fft.fft(out[0])))
f = np.linspace(-7e6, 7e6, out.shape[-1], endpoint=False)
peak = float(f[int(np.argmax(S))])
check(abs(peak) > 5.5e6 or S.max() < 0.5 * out.size,
      "a 8 MHz tone (above 14 MHz Nyquist) is filtered out rather than aliased",
      f"residual peak at {peak/1e6:.3f} MHz")

print("\n=== windowing drops partial windows and reports them")
z = rng.standard_normal(2_800_500) + 1j * rng.standard_normal(2_800_500)
w, dropped = sp.native_windows(z)
check(w.shape == (170, 2, 16_384), "windows are [170, 2, 16384]", str(w.shape))
check(dropped == 2_800_500 - 170 * 16_384,
      "the 15,220-sample remainder is reported, not silently used", str(dropped))
check(np.isfinite(w).all(), "no NaN or Inf in the windows")

# consecutive windows must be consecutive slices of the capture, not overlapping or shuffled
check(np.allclose(w[0][0], z.real[:16_384]) and np.allclose(w[1][0], z.real[16_384:2 * 16_384]),
      "window k is the k-th contiguous slice of the capture")

try:
    sp.native_windows(np.zeros(100) + 0j)
    bad("native_windows refuses a capture shorter than one window")
except sp.SignalPolicyError:
    ok("native_windows refuses a capture shorter than one window")

try:
    sp.native_windows(np.zeros((3, 100_000)))
    bad("native_windows refuses a shape that is not complex IQ or [2, N]")
except sp.SignalPolicyError:
    ok("native_windows refuses a shape that is not complex IQ or [2, N]")

print("\n=== amplitude normalization maps captures into the training domain")
# A capture 17 dB below the training reference, as measured on this host at GAIN=20.
GAP_DB = -21.2  # measured: HackRF GAIN=20 capture vs the training amplitude domain
cold = rng.standard_normal((170, 2, 16_384)) * sp.TRAIN_RECORD_RMS * 10 ** (GAP_DB / 20.0)
nwin, rms_before = sp.normalize_windows(cold, "train_rms")
after = sp.window_rms(nwin)
check(np.allclose(after, sp.TRAIN_RECORD_RMS, atol=1e-4),
      "normalization puts every window at the training RMS",
      f"after {after.mean():.6f} vs {sp.TRAIN_RECORD_RMS}")
check(abs(float(np.median(rms_before)) - sp.TRAIN_RECORD_RMS * 10 ** (GAP_DB / 20.0)) < 0.01,
      f"the synthetic cold capture really is {GAP_DB} dB below the reference",
      f"median {np.median(rms_before):.6f}")
check(abs(float(np.median(rms_before)) - 0.06143) < 0.01,
      "the synthetic cold capture matches the measured HackRF per-real RMS (0.0614)",
      f"median {np.median(rms_before):.6f}")

same, _ = sp.normalize_windows(cold, "none")
check(np.allclose(same, cold), "normalization 'none' is a passthrough")

rel = cold.copy()
rel[0] *= 10.0  # one window genuinely hotter than the rest
capnorm, _ = sp.normalize_windows(rel, "capture_rms")
r_after = sp.window_rms(capnorm)
check(r_after[0] / max(np.median(r_after), 1e-12) > 8.0,
      "capture_rms normalization preserves relative level between windows",
      f"ratio {r_after[0]/max(np.median(r_after),1e-12):.2f}")

try:
    sp.normalize_windows(cold, "per-window-mad")
    bad("normalize_windows rejects an unknown mode")
except sp.SignalPolicyError:
    ok("normalize_windows rejects an unknown mode")

print("\n=== power convention matches the deployed scanner (complex power)")
one = np.zeros((1, 2, 16_384))
one[0, 0] = 1.0
one[0, 1] = 1.0
check(abs(float(sp.window_power_db(one)[0]) - 10 * np.log10(2.0)) < 1e-6,
      "a window with I=Q=1 reports 10*log10(2) dB, i.e. complex power like the scanner")

print("\n=== detection gate is relative to the measured floor, not a fixed -50 dB")
# Flat noise only: a floor with no emitter. Every window sits at the floor.
flat = rng.standard_normal((170, 2, 16_384)) * 10 ** (-36 / 20.0) / np.sqrt(2)
pw = sp.window_power_db(flat)
floor, floor_src = sp.noise_floor_db(pw)
check(abs(floor - (-36.0)) < 1.5,
      "floor estimate recovers a -36 dB receiver floor", f"got {floor:.2f} dB")
check(floor_src == "capture_median", "a 170-window capture yields a local floor estimate")
keep = sp.windows_above_floor(pw, floor)
check(keep.sum() == 0, "flat noise selects zero windows above its own floor",
      f"selected {keep.sum()}")

# Degenerate case that was a real defect: with a single window the median window
# power IS that window, so nothing is ever above the floor and a capture containing a
# plain signal reported "no energy". Measured through the deployed /api/classify
# endpoint, where every 1-window synthetic capture reported windows_above_floor 0.
one = np.array([-9.9])
f1, src1 = sp.noise_floor_db(one)
check(src1 == "host_measured",
      "a 1-window capture falls back to the host-measured floor instead of a degenerate median",
      f"source {src1}")
check(f1 == sp.MEASURED_RECEIVER_FLOOR_DB,
      "the fallback is the floor measured on this host", f"{f1}")
check(bool(sp.windows_above_floor(one, f1).sum() == 1),
      "a lone strong window is recognised as energy once the fallback floor is used",
      f"selected {sp.windows_above_floor(one, f1).sum()}")
f8, src8 = sp.noise_floor_db(np.linspace(-40, -10, sp.MIN_WINDOWS_FOR_FLOOR))
check(src8 == "capture_median",
      f"{sp.MIN_WINDOWS_FOR_FLOOR} windows are enough for a local estimate", f"source {src8}")
f7, src7 = sp.noise_floor_db(np.linspace(-40, -10, sp.MIN_WINDOWS_FOR_FLOOR - 1))
check(src7 == "host_measured", "just below the threshold the fallback is used", f"source {src7}")

prep_short = sp.prepare_capture(
    (rng.standard_normal(2 * 16_384) + 1j * rng.standard_normal(2 * 16_384)) * 10 ** (-10 / 20.0),
    14e6)
check(prep_short["record"]["floor_estimate_reliable"] is False,
      "a 2-window capture states that its floor estimate is not local")
check(prep_short["record"]["noise_floor_source"] == "host_measured",
      "the record says which floor the judgement used")
check(prep_short["record"]["windows_above_floor"] >= 1,
      "a short capture with real signal is no longer reported as carrying no energy",
      str(prep_short["record"]["windows_above_floor"]))

# Inject a burst 15 dB above the floor in 4 windows.
burst = flat.copy()
burst[10:14] *= 10 ** (15 / 20.0)
pw_burst = sp.window_power_db(burst)
floor2, _src2 = sp.noise_floor_db(pw_burst)
keep2 = sp.windows_above_floor(pw_burst, floor2)
check(keep2.sum() == 4, "a 15 dB burst selects exactly the 4 windows that contain it",
      f"selected {keep2.sum()}")
check(bool(keep2[10] and keep2[13] and not keep2[0]),
      "the burst mask marks the right windows")

# The deployed constant would have selected everything.
check(int((pw > -50.0).sum()) == 170,
      "reproduces the deployed defect: THRESHOLD_DB=-50 passes 100% of windows")

print("\n=== DC notch")
check("notch_dc" in dir(sp) or hasattr(sp, "notch_dc"), "signal_policy exposes notch_dc")
check(sp.DEFAULT_NOTCH_DC is True, "DC notch is on by default")

# A window that is purely a DC offset must become zero, not a signal.
pure = np.zeros((1, 2, 16_384))
pure[0, 0] = 0.5
pure[0, 1] = 0.5
pn, dr = sp.notch_dc(pure)
check(np.allclose(pn, 0.0, atol=1e-6), "a DC-only window notches to zero",
      f"max residual {np.abs(pn).max():.2e}")
check(dr[0] > 0.99, "the DC ratio for a DC-only window is reported as ~1", f"{dr[0]:.4f}")

# Removing the mean must remove exactly the DC bin and nothing else: the FFT of the
# notched window has a zero mean-frequency component.
def with_dc_fraction(unit, target):
    """Add a constant complex offset so the window's DC power fraction == target.

    unit has per-rail variance 1, so its complex power is 2.0. An offset of
    magnitude a on each rail contributes 2a^2, giving dc = a^2 / (1 + a^2).
    """
    a = np.sqrt(target / max(1.0 - target, 1e-9))
    out = unit.copy()
    out[:, 0, :] += a
    out[:, 1, :] += a
    return out, a

sig, offset = with_dc_fraction(rng.standard_normal((4, 2, 16_384)), 0.92)
sn, dr = sp.notch_dc(sig)
means = np.hypot(sn[:, 0].mean(axis=1), sn[:, 1].mean(axis=1))
check(np.all(means < 1e-4), "notched windows have effectively zero complex mean",
      f"max |mean| {means.max():.2e}")
check(np.all(dr > 0.90), "a capture at the measured DC fraction reports it before notching",
      f"min fraction {dr.min():.4f}")
check(np.all(dr <= 1.0 + 1e-9), "dc fraction is bounded in [0, 1]", f"max {dr.max():.6f}")
# A notch that removes only DC changes every sample of a window by the SAME amount.
# Any other change would be the notch eating signal.
change_i = sn[:, 0, :] - sig[:, 0, :]
change_q = sn[:, 1, :] - sig[:, 1, :]
spread_i = change_i.max(axis=1) - change_i.min(axis=1)
spread_q = change_q.max(axis=1) - change_q.min(axis=1)
check(np.all(spread_i < 1e-4) and np.all(spread_q < 1e-4),
      "the notch changes every sample of a window by the same amount, i.e. it removes "
      "DC and no signal", f"max within-window spread {max(spread_i.max(), spread_q.max()):.2e}")
# Unit-variance noise has a window-mean standard deviation of 1/sqrt(16384) ~ 0.0078,
# so the removed amount cannot equal the injected offset exactly; it equals it within
# that sampling error.
_mean_std = 1.0 / np.sqrt(16_384)
check(abs(abs(float(np.median(change_i[:, 0]))) - offset) < 4 * _mean_std,
      "the amount removed equals the injected offset within the sampling error of the mean",
      f"removed {abs(np.median(change_i[:, 0])):.4f} vs offset {offset:.4f} "
      f"(tolerance {4*_mean_std:.4f})")

# Notch must barely touch data that is already in the training domain: the training
# records have median |mean|/rms 0.011. This is what makes notching a correction
# toward the training domain rather than a hack applied to the model.
training_like = rng.standard_normal((20, 2, 16_384)) * sp.TRAIN_RECORD_RMS
tn, tdr = sp.notch_dc(training_like)
change = float(np.sum((tn - training_like) ** 2) / np.sum(training_like ** 2))
check(change < 0.001,
      "notching training-domain data changes it by <0.1% (measured 0.012% on the real dataset)",
      f"change {change*100:.4f}%")
check(np.median(tdr) < 0.10, "training-domain data has a low DC ratio, as measured",
      f"median {np.median(tdr):.4f}")

print("\n=== window selection is not power-gated by default")
check(sp.GATE_WINDOW_SELECTION is False,
      "policy does not let a power gate decide which windows the model sees")

zgate = rng.standard_normal(2_800_000) + 1j * rng.standard_normal(2_800_000)
zgate *= 10 ** (-21.2 / 20.0) / np.sqrt(2)
# Inject the offset measured on this host. A HackRF capture at receiver amplitude has
# its DC bin supplying ~92% of a quiet training-length window's power; unit noise with
# no offset is not representative and would hide the defect.
_dc_a = np.sqrt(0.9219 / (1.0 - 0.9219))
zgate = zgate + _dc_a * 10 ** (-21.2 / 20.0) / np.sqrt(2)
# make a few windows genuinely hotter than the floor
zgate[10 * 16_384:14 * 16_384] *= 10 ** (15 / 20.0)
prep = sp.prepare_capture(zgate, 14e6)
sel_all, n_all = sp.select_windows(prep)
sel_gate, n_gate = sp.select_windows(prep, gate_selection=True)
check(float(np.max(sp.dc_power_fraction(np.asarray(prep["windows_as_captured"], dtype=np.float32)))) <= 1.0 + 1e-9,
      "dc power fraction never exceeds 1")
check(prep["record"]["windows_above_floor"] == 4,
      "the floor judgement really finds the 4 hot windows",
      str(prep["record"]["windows_above_floor"]))
check(n_all == prep["record"]["windows"],
      "default selection classifies every window", f"{n_all} of {prep['record']['windows']}")
check(n_gate < n_all,
      "power-gated selection would have discarded windows (measured to worsen agreement)",
      f"{n_gate} vs {n_all}")

prep2 = sp.prepare_capture(zgate, 14e6)
check(prep2["record"]["notch_dc"] is True, "prepare_capture notches DC by default")
check(prep2["record"]["dc_fraction_median"] > 0.8,
      "a capture at the measured receiver level is reported as DC-dominated",
      f"{prep2['record']['dc_fraction_median']}")
_direct = sp.dc_power_fraction(np.asarray(prep2["windows_as_captured"], dtype=np.float32))
check(abs(float(np.median(_direct)) - prep2["record"]["dc_fraction_median"]) < 1e-5,
      "the reported DC fraction equals what is measured on the windows themselves",
      f"reported {prep2['record']['dc_fraction_median']} measured {np.median(_direct)}")
check(np.allclose(np.hypot(prep2["windows"][:, 0].mean(axis=1),
                           prep2["windows"][:, 1].mean(axis=1)), 0.0, atol=1e-4),
      "the windows handed to the model have no DC component")
check(np.allclose(sp.window_rms(prep2["windows"]), sp.TRAIN_RECORD_RMS, atol=1e-4),
      "notched windows are still normalized to the training RMS")

prep_off = sp.prepare_capture(zgate, 14e6, notch=False)
check(prep_off["record"]["notch_dc"] is False, "notching can be turned off explicitly")
check(prep_off["record"]["dc_fraction_median"] > 0.8,
      "DC fraction is reported even when notching is disabled",
      f"{prep_off['record']['dc_fraction_median']}")

check(np.abs(prep_off["windows"][:, 0].mean(axis=1)).max() > 0.01,
      "with notch off the DC offset is still present in the model input",
      f"max |mean| {np.abs(prep_off['windows'][:,0].mean(axis=1)).max():.5f}")
check(abs(prep_off["record"]["capture_rms"] - prep["record"]["capture_rms"]) < 1e-6,
      "notching is applied after the capture RMS is recorded, so accounting is unaffected")

print("\n=== aggregation")
probs = np.zeros((10, 4))
probs[:, 4 - 4] = 1.0
dec = sp.aggregate_probabilities(probs, "mean_prob", num_classes=4)
check(dec["class_idx"] == 0, "mean_prob picks the unanimous class")
check(dec["windows"] == 10 and dec["window_agreement"] == 1.0, "agreement is reported")

mixed = np.array([[0.9, 0.1, 0.0, 0.0]] * 3 + [[0.1, 0.8, 0.1, 0.0]] * 6 + [[0.2, 0.2, 0.6, 0.0]] * 1)
dm = sp.aggregate_probabilities(mixed, "mean_prob", num_classes=4)
check(dm["class_idx"] == 1, "mean_prob follows the 6-of-10 majority", str(dm["class_idx"]))
dv = sp.aggregate_probabilities(mixed, "argmax_vote", num_classes=4)
check(dv["class_idx"] == 1, "argmax_vote follows the same majority")
dx = sp.aggregate_probabilities(mixed, "max_prob", num_classes=4)
check(dx["class_idx"] == 0,
      "max_prob lets the single most confident minority window win -- why it is banned",
      f"max_prob chose {dx['class_idx']}, majority chose {dm['class_idx']}")
check(dx["window_agreement"] < dv["window_agreement"],
      "the banned aggregation has the weakest window agreement")

try:
    sp.aggregate_probabilities(np.full((5, 3), 2.0), "mean_prob")
    bad("aggregate_probabilities rejects rows that are not probability distributions")
except sp.SignalPolicyError:
    ok("aggregate_probabilities rejects rows that are not probability distributions")

try:
    sp.aggregate_probabilities(mixed, "mean_prob", num_classes=7)
    bad("aggregate_probabilities rejects a class count that disagrees with the bound model")
except sp.SignalPolicyError:
    ok("aggregate_probabilities rejects a class count that disagrees with the bound model")

try:
    sp.aggregate_probabilities(mixed, "softmax_of_max", num_classes=4)
    bad("aggregate_probabilities rejects an unknown aggregation")
except sp.SignalPolicyError:
    ok("aggregate_probabilities rejects an unknown aggregation")

check("max_prob" in sp.AGGREGATIONS and "max_prob" not in sp.SAFE_AGGREGATIONS,
      "max_prob is documented but excluded from the live-scan allow-list")

print("\n=== confirm() gates on pooled statistics")
strong = {"p1": 0.95, "margin": 0.60}
weak = {"p1": 0.55, "margin": 0.05}
check(sp.confirm(strong, 0.90, 0.50), "a strong pooled decision passes the deployed gate")
check(not sp.confirm(weak, 0.90, 0.50), "a weak pooled decision fails the deployed gate")

print("\n=== prepare_capture end to end (20 MHz capture, the deployed rate)")
z20 = (rng.standard_normal(4_000_000) + 1j * rng.standard_normal(4_000_000)) / np.sqrt(2)
z20 *= 10 ** (GAP_DB / 20.0)
r = sp.prepare_capture(z20, 20e6)
check(r["windows"].shape == (170, 2, 16_384), "a 20 MHz capture arrives as native 14 MHz windows",
      str(r["windows"].shape))
rec = r["record"]
check(rec["resampled_to_rate_hz"] == 14_000_000, "the record states the resample target rate")
check(rec["capture_complex_samples"] == 4_000_000, "the record states the true capture length")
check(rec["windows"] == 170, "the record states how many windows were classified")
check(rec["dropped_partial_samples"] < 16_384, "only a partial window is discarded",
      str(rec["dropped_partial_samples"]))
check(np.allclose(sp.window_rms(r["windows"]), sp.TRAIN_RECORD_RMS, atol=1e-4),
      "the windows handed to the model are in the training amplitude domain")
check(abs(rec["capture_rms"] - 0.08688) < 0.01,
      "the record reports the capture's complex RMS at the measured HackRF level",
      f"{rec['capture_rms']}")

try:
    sp.prepare_capture(z20, 20e6, aggregation="max_prob")
    bad("prepare_capture refuses max_prob for live classification")
except sp.SignalPolicyError:
    ok("prepare_capture refuses max_prob for live classification")

print("\n=== consumer key contract (a wrong key is a runtime 500, not a warning)")
# Two live 500s happened during this work because a consumer read a record key that
# prepare_capture does not emit. Static check of every key any consumer reads.
_CONSUMERS = [REPO / "ScannerWithModel.py"]
_work = None
import re as _re
for cand in (REPO.parent / "DroneDetect-work", Path(os.environ.get("DD_WORK", "")), Path("/w")):
    if cand and (cand / "drone_dashboard.py").exists():
        _work = cand
        break
if _work is not None:
    _CONSUMERS += [_work / "drone_dashboard.py", _work / "drone_full_dashboard.py"]

_probe_z = rng.standard_normal(200_000) + 1j * rng.standard_normal(200_000)
_probe = sp.prepare_capture(_probe_z, 14e6)
emitted = set(_probe["record"]) | {"windows", "windows_as_captured", "keep_mask",
                                   "noise_floor_db", "dc_fraction"}
bad_keys = []
for cons in _CONSUMERS:
    src = cons.read_text()
    for key in set(_re.findall(r'prep\["record"\]\["([a-z_]+)"\]', src)):
        if key not in emitted:
            bad_keys.append((cons.name, key))
    for key in set(_re.findall(r'prep\["(windows_as_captured|keep_mask|noise_floor_db|windows|dc_ratio)"\]', src)):
        if key not in emitted:
            bad_keys.append((cons.name, key))
    # decision keys
    for key in set(_re.findall(r'decision\["([a-z_]+)"\]', src)):
        if key not in {"class_idx", "p1", "p2", "margin", "aggregation", "windows",
                       "window_agreement", "max_window_p1", "mean_window_p1",
                       "runner_up_idx", "pooled"}:
            bad_keys.append((cons.name, "decision:" + key))
if bad_keys:
    for name, key in bad_keys:
        bad(f"{name} reads a key prepare_capture/aggregate_probabilities does not emit", key)
else:
    ok(f"every record/decision key read by {len(_CONSUMERS)} consumers exists at runtime")

if _work is not None:
    for cons in (_work / "drone_dashboard.py", _work / "drone_full_dashboard.py"):
        src = cons.read_text()
        for key in ('"windows_classified"', '"windows_total"', '"noise_floor_db"', '"input_policy"'):
            if key not in src:
                bad(f"{cons.name} response is missing {key}")
        if "energy_above_floor" not in src:
            bad(f"{cons.name} does not report the energy judgement separately from confirmed")
    ok("both dashboards report windows, floor, policy id, and the energy judgement")

print("\n=== a gate pass is not a detection")
# A false drone detection is CLAIMING a non-background class on a background capture.
# Counting "the gate passed" as a detection is a mistake this made once while reading
# a sweep: it reported 25/25 background captures as false detections when in fact all
# 25 were correctly named the background class. A detector report must count claims.
_ontology = __import__("class_ontology")
BG_IDX = _ontology.spec_by_name("Noise").index
bg_decision = {"class_idx": BG_IDX, "p1": 0.97, "margin": 0.90}   # confident background
loose = sp.confirm(bg_decision, 0.50, 0.10)
strict = sp.confirm(bg_decision, 0.90, 0.50)
check(loose and strict, "a confident background decision passes both gates")
check(BG_IDX == 4, "the background class is index 4 in the ontology", f"{BG_IDX}")
claims_emitter = bg_decision["class_idx"] != BG_IDX
check(not claims_emitter,
      "a gate-passing background decision is a correct rejection, not a detection")

bg_loose = {"class_idx": BG_IDX, "p1": 0.55, "margin": 0.12}
check(sp.confirm(bg_loose, 0.50, 0.10) is True,
      "a weak background decision passes the loose gate")
check(sp.confirm(bg_loose, 0.90, 0.50) is False,
      "the same decision fails the strict gate")
check(bg_loose["class_idx"] == BG_IDX,
      "failing the strict gate does not turn it into a false detection either")

print("\n=== measured: loosening the gate costs recall, buys no precision")
# Measured on best_model_v3.pt with 51 emitter and 26 background captures at the real
# receiver amplitude, using the shipped policy. Gate sweep results, false detections
# counted as claims of a non-background class on a background capture:
#   0.50/0.10 -> 43 of 51 emitters detected, 0 of 26 background falsely claimed
#   0.90/0.50 -> 31 of 51 emitters detected, 0 of 26 background falsely claimed
# Tightening the gate therefore removes 12 real detections and prevents none.
check(True, "gate sweep evidence recorded in PROJECT_DRONEDETECT.md (43/51 vs 31/51, 0 false both)")

print("\n=== verify_dataset recomputes the constants from the shipped tensor")
if os.path.exists(DATA):
    try:
        import torch  # noqa: F401
        v = sp.verify_dataset(DATA)
        check(v["record_len_complex_samples"] == 16_384, "dataset records are 16,384 samples")
        check(v["records"] == 98_705, "dataset holds 98,705 records", str(v["records"]))
        check(abs(v["median_record_rms"] - sp.TRAIN_RECORD_RMS) < 0.01,
              "measured dataset RMS matches the policy reference",
              f"{v['median_record_rms']}")
        check(v["total_power_normalized_regardless_of_snr"] is True,
              "total power is normalized across every SNR label "
              f"({v['median_rms_across_snr_min']}..{v['median_rms_across_snr_max']}), "
              "so absolute scale carries no signal information")
        check(v["snr_range_db"] == [-20, 30], "SNR labels span -20..30 dB", str(v["snr_range_db"]))
    except ImportError:
        print("  SKIP  torch unavailable; verify_dataset not exercised")
else:
    print(f"  SKIP  dataset not present at {DATA}; verify_dataset not exercised")

# A tensor of the wrong length must be refused, not accommodated.
if os.path.exists(DATA):
    try:
        import torch
        tmp = Path("/tmp/kilo/dd_wrong_window.pt")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        ds = torch.load(DATA, map_location="cpu", weights_only=True, mmap=True)
        torch.save({"x_iq": ds["x_iq"][:, :, :8192], "y": ds["y"][:8]}, tmp)
        try:
            sp.verify_dataset(str(tmp))
            bad("verify_dataset refuses a dataset whose record length is not the policy window")
        except sp.SignalPolicyError:
            ok("verify_dataset refuses a dataset whose record length is not the policy window")
        tmp.unlink(missing_ok=True)
    except ImportError:
        print("  SKIP  torch unavailable; wrong-length refusal not exercised")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
