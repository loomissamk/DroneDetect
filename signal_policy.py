#!/usr/bin/env python3
"""signal_policy.py -- the input preprocessing the checkpoint was actually trained for.

class_ontology.py guarantees the output labels are correct. It cannot say anything
about the INPUT. This module is the input half of that contract.

Why it exists
-------------
The deployed scanners captured at 20 MHz, truncated the capture to a single leading
1,048,576-sample window, fed that one window, and reported its argmax. Every step of
that was wrong in a way that produced no error, only wrong numbers:

1. SAMPLE RATE. The training data is 14 MHz captures. Upstream states
   "signal vectors of length of 1048576 samples, which corresponds to approx. 74.9ms
   at 14MHz", and the reference loader path is
   `sigfreq_2440_samplefreq_14_inputlength_1048576_normsignal_carrier_normnoise_mean_movavgwinsize_256`.
   The scanner sampled at 20 MHz. The same antenna and the same emission therefore
   arrived with 1.43x more samples per second than the model had ever seen, so a
   1,048,576-sample window covered 52.4 ms instead of 74.9 ms.

2. WINDOW LENGTH. `best_model.pt` was trained on records of 16,384 complex samples
   (data/kaggle_drone_rf/dataset.pt: x_iq = (98705, 2, 16384)), which is 1.17 ms at
   14 MHz. Feeding 1,048,576 samples in one shot is not an error -- the network ends
   in AdaptiveMaxPool1d(64) -- it is an out-of-distribution input. The pooled
   representation summarizes 17,476 samples per temporal token instead of 64.

3. DISCARD. 4,000,000 samples were captured and 1,048,576 were used, so 2,951,424
   (73.8%) were dropped silently.

4. AMPLITUDE. The dataset normalizes TOTAL power to RMS 0.7066 (1/sqrt(2)) at every
   SNR from -20 dB to +30 dB. Absolute scale therefore carries no signal information
   in the training domain, and the model is amplitude-sensitive anyway. HackRF
   captures at gain 20 measured RMS 0.087-0.105, i.e. ~17 dB below the training
   reference. Feeding that unnormalized is the single largest accuracy loss measured.

5. DETECTION GATE. `THRESHOLD_DB = -50` compares against a measured receiver noise
   floor of ~-36 dB, so it passed 100.00% of windows in both test captures. The gate
   never gated anything. Together with a label array that had index 4 as "Taranis"
   instead of "Noise", a correct background rejection was displayed as a Taranis
   detection, which is how dronedetect.log accumulated 4,235 Taranis lines.

Measured effect, same checkpoint, same held-out records, CPU only
----------------------------------------------------------------
Leading-window truncation (what was deployed), over 170-window captures:
    accuracy 0.5294 at 14 MHz capture, 0.4510 at 20 MHz capture
    background false-positive rate 0.269 and 0.423
Native 16,384-sample windows + mean-probability aggregation + per-window RMS
normalization to the training reference:
    accuracy 0.6961, background false-positive rate 0.000
    gated detections 17 with 0 of them background
Unnormalized at a measured capture level (-17 dB): accuracy 0.2745.
max-probability aggregation is unsafe: background false-positive rate 0.731-0.769.

Nothing here is a claim about real-world drone detection. There are no recorded live
RF field labels in this workspace, so every number above comes from the Kaggle dataset
and from synthetic captures assembled from it. See PROJECT_DRONEDETECT.md.

Pure numpy/scipy. Importable without torch, so the policy is testable on its own.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

POLICY_ID = "dronedetect-input-policy"
POLICY_VERSION = "1.0.0"

# ---------------------------------------------------------------- training domain
# Provenance for the sample rate, both from the dataset owner:
#   Kaggle description: "...length of 1048576 samples, which corresponds to approx.
#   74.9ms at 14MHz"
#   Reference loader (github.com/sgluege/Robust-Drone-Detection-and-Classification):
#   .../sigfreq_2440_samplefreq_14_inputlength_1048576_normsignal_carrier_normnoise_...
TRAIN_SAMPLE_RATE_HZ = 14_000_000

# Measured from the shipped training tensor, not from documentation.
TRAIN_WINDOW_SAMPLES = 16_384

# Amplitude domain, measured on the shipped tensor over 98,705 records.
#
# Convention, stated explicitly because mixing the two conventions silently shifts
# every threshold by 3 dB:
#   window_rms            = sqrt(mean over BOTH I and Q samples)      (per real sample)
#   complex power         = mean(|I + jQ|^2) = 2 * (window_rms)^2
#
# Median over the dataset: window_rms 0.70655 and complex power 0.99843, i.e. the
# complex signal RMS is 1.0 and each of I and Q has RMS 1/sqrt(2) = 0.70711. Both
# statements are the same fact; TRAIN_RECORD_RMS is the per-real-sample one because
# that is the statistic normalize_windows() equalises.
#
# The reference is constant across every SNR label from -20 dB to +30 dB: the median
# window_rms per SNR spans only 0.70510..0.70709. That is what "total power normalized
# regardless of SNR" looks like in the data, and it is why scaling a capture to this
# reference is correct: SNR survives as the ratio of signal energy to noise energy
# inside the window, not as absolute scale.
TRAIN_RECORD_RMS = 0.70657
TRAIN_RECORD_POWER = 2.0 * TRAIN_RECORD_RMS ** 2  # complex power, mean|I+jQ|^2
TRAIN_RECORD_RMS_TOLERANCE = 0.05

TRAIN_RECORD_WINDOW_MS = TRAIN_WINDOW_SAMPLES / TRAIN_SAMPLE_RATE_HZ * 1000.0  # 1.170 ms

# ---------------------------------------------------------------- policy defaults
# Capturing at the training rate is preferred. The 20 MHz path is measured to be
# equivalent under mean-probability aggregation (0.6961 both ways), so capture rate is
# a hardware choice here, not an accuracy choice.
DEFAULT_CAPTURE_RATE_HZ = TRAIN_SAMPLE_RATE_HZ
DEFAULT_RECORD_SECONDS = 0.2          # 2,800,000 samples at 14 MHz = 170 windows
AGGREGATIONS = ("mean_prob", "argmax_vote", "max_prob")
SAFE_AGGREGATIONS = ("mean_prob", "argmax_vote")
DEFAULT_AGGREGATION = "mean_prob"
DEFAULT_NORMALIZATION = "train_rms"
NORMALIZATIONS = ("train_rms", "capture_rms", "none")

# DC offset removal. A HackRF One is a direct-conversion receiver with a well-known
# DC offset.
#
# DC content is measured as a POWER FRACTION, which is provably in [0, 1]:
#     dc_fraction = mean(mean(I)^2 + mean(Q)^2) / (mean(I^2) + mean(Q^2))
# i.e. the fraction of the window's complex power sitting in its DC bin. Comparing
# |mean| against an RMS is NOT that ratio and can exceed 1; do not reintroduce it.
#
# Measured on this host. Real captures, per 16,384-sample window: median DC power
# fraction 0.9219 at 14 MHz and 0.8974 at 20 MHz. Whole-capture, the same offsets are
# only 0.031 and 0.020 -- the offset looks mild until the window is the size the model
# was trained on, because a quiet training-length window contains very little signal.
# The shipped training records are the opposite: median 0.000065, p99 0.002967, and
# only 0.05% of 20,000 sampled records exceed 0.10.
#
# So without notching, the dominant feature in a quiet window is something that is
# essentially never present in training, and the model answers with a brand name.
# Measured on the real captures, notching raises window agreement from 0.20-0.60 to
# 0.86-0.95 and makes both shipped checkpoints report the background class. On
# synthetic captures carrying the measured offset, notching is what makes detection
# possible at all: with the offset present and no notch, emitter recall is 0.000 on
# both best_model.pt and best_model_v3.pt; notched, best_model_v3.pt reaches
# accuracy 0.7286, macro F1 0.4855 and emitter recall 0.578 with 0 background false
# positives out of 25 background captures. On captures with no offset notching is
# neutral (0.4848 accuracy either way), and applied to 3,000 held-out training records
# it changes the data by 0.012% in total squared energy and moves accuracy by +0.0013.
DEFAULT_NOTCH_DC = True

# Measured, recorded for reference, deliberately NOT used as a rejection threshold.
# A guard that refused windows whose DC power fraction exceeded the training p99 was
# tried and measured: it collapsed emitter recall from 0.150 to 0.000 and accuracy
# from 0.4848 to 0.3939, because it refused the very windows that contained the
# emission. Removing the offset is safe; refusing windows is not.
MEASURED_CAPTURE_DC_FRACTION_P50 = 0.9219
MEASURED_TRAINING_DC_FRACTION_P50 = 0.000065
MEASURED_TRAINING_DC_FRACTION_P99 = 0.002967
MEASURED_TRAINING_DC_FRACTION_MAX = 0.414483

# Whether a power gate decides WHICH WINDOWS GET CLASSIFIED.
#
# Measured on the real captures: restricting classification to windows above the
# noise floor concentrates the decision on a handful of windows and makes it worse.
# On the 14 MHz capture it left 5 of 61 windows, window agreement fell to 0.40, and
# one checkpoint answered "Turnigy" with p1 0.909 on a capture whose strongest
# spectral feature is the receiver's own DC offset. Classifying all 61 windows
# instead gives agreement 0.89-0.90 and both shipped checkpoints answer the
# background class. On the synthetic set, above-floor selection discarded 111 of
# 170 windows per capture while adding no correct detections.
#
# So the floor is a REPORTED quantity and an energy judgement, not a filter on what
# the model is allowed to see. Aggregation over all windows is what the measurements
# support; the confidence gate is what decides whether a name is reported.
GATE_WINDOW_SELECTION = False

# A receiver noise floor measured on this host at GAIN=20, 14 MHz and 20 MHz:
# -35.87 dB and -36.02 dB respectively. THRESHOLD_DB=-50 passes 100% of windows.
MEASURED_RECEIVER_FLOOR_DB = -36.0

# A detection must sit this far above the floor of the capture it came from. The
# constant below was chosen to pass the strongest genuine in-band feature found in
# the test captures (49.5 dB / 51.3 dB above the local median) while rejecting the
# floor itself; it is not an RF-physics constant and must be re-measured per site.
DETECTION_MARGIN_DB = 12.0


class SignalPolicyError(ValueError):
    pass


def policy_descriptor() -> Dict[str, object]:
    """Everything a report or an API response needs to state how input was prepared."""
    return {
        "policy_id": POLICY_ID,
        "policy_version": POLICY_VERSION,
        "train_sample_rate_hz": TRAIN_SAMPLE_RATE_HZ,
        "train_window_samples": TRAIN_WINDOW_SAMPLES,
        "train_window_ms": round(TRAIN_RECORD_WINDOW_MS, 4),
        "train_record_rms": TRAIN_RECORD_RMS,
        "aggregation": DEFAULT_AGGREGATION,
        "normalization": DEFAULT_NORMALIZATION,
        "measured_receiver_floor_db": MEASURED_RECEIVER_FLOOR_DB,
        "min_windows_for_floor_estimate": MIN_WINDOWS_FOR_FLOOR,
        "detection_margin_db": DETECTION_MARGIN_DB,
        "notch_dc": DEFAULT_NOTCH_DC,
        "gate_window_selection": GATE_WINDOW_SELECTION,
        "aggregations_allowed": list(SAFE_AGGREGATIONS),
        "measured_capture_dc_fraction_p50": MEASURED_CAPTURE_DC_FRACTION_P50,
        "measured_training_dc_fraction_p99": MEASURED_TRAINING_DC_FRACTION_P99,
    }


# ---------------------------------------------------------------- capture plan
def capture_plan(record_seconds: float = DEFAULT_RECORD_SECONDS,
                 capture_rate_hz: float = DEFAULT_CAPTURE_RATE_HZ) -> Dict[str, object]:
    """Translate a capture duration into sample counts for both rates."""
    if record_seconds <= 0:
        raise SignalPolicyError(f"record_seconds must be positive, got {record_seconds}")
    n_capture = int(round(capture_rate_hz * record_seconds))
    windows = n_capture // TRAIN_WINDOW_SAMPLES
    plan = {
        "capture_rate_hz": int(capture_rate_hz),
        "record_seconds": float(record_seconds),
        "capture_complex_samples": n_capture,
        "capture_ms": round(n_capture / capture_rate_hz * 1000.0, 3),
        "train_window_samples": TRAIN_WINDOW_SAMPLES,
        "native_windows": windows,
        "unused_samples": n_capture - windows * TRAIN_WINDOW_SAMPLES,
        "needs_resample": capture_rate_hz != TRAIN_SAMPLE_RATE_HZ,
        "resample_ratio": (TRAIN_SAMPLE_RATE_HZ, int(capture_rate_hz)),
        "train_rate_samples_after_resample": int(round(
            n_capture * TRAIN_SAMPLE_RATE_HZ / capture_rate_hz
        )) if capture_rate_hz != TRAIN_SAMPLE_RATE_HZ else n_capture,
    }
    if windows < 1:
        raise SignalPolicyError(
            f"capture of {n_capture} samples at {capture_rate_hz/1e6:.1f} MHz for "
            f"{record_seconds}s yields no native {TRAIN_WINDOW_SAMPLES}-sample window; "
            f"raise record_seconds to at least "
            f"{TRAIN_WINDOW_SAMPLES / capture_rate_hz:.4f}s"
        )
    return plan


def resample_to_train_rate(iq: np.ndarray, capture_rate_hz: float) -> Tuple[np.ndarray, float]:
    """Rational resample to TRAIN_SAMPLE_RATE_HZ.

    resample_poly is a polyphase FIR resampler: it filters before decimating, so the
    20 MHz -> 14 MHz path does not alias. Capture-side anti-aliasing is still the
    radio's job: pass -b (baseband filter width) at or below the capture rate.
    """
    iq = np.asarray(iq)
    if capture_rate_hz == TRAIN_SAMPLE_RATE_HZ:
        return iq, float(capture_rate_hz)
    from math import gcd
    from scipy.signal import resample_poly

    num = int(round(TRAIN_SAMPLE_RATE_HZ))
    den = int(round(capture_rate_hz))
    if num <= 0 or den <= 0:
        raise SignalPolicyError(f"invalid capture rate {capture_rate_hz}")
    g = gcd(num, den)
    out = resample_poly(iq, num // g, den // g, axis=-1)
    return out.astype(iq.dtype if np.iscomplexobj(iq) else np.float32, copy=False), float(TRAIN_SAMPLE_RATE_HZ)


# ---------------------------------------------------------------- windowing
def native_windows(iq: np.ndarray,
                   window: int = TRAIN_WINDOW_SAMPLES) -> Tuple[np.ndarray, int]:
    """Split a capture into whole training-length windows.

    Returns ([W, 2, window], dropped_samples). Partial windows are dropped and
    reported: a truncated final window is a different-length input than the model was
    trained on, which is the defect this module exists to remove.
    """
    iq = np.asarray(iq)
    if iq.ndim == 1:
        if not np.iscomplexobj(iq):
            raise SignalPolicyError(
                "1-D input must be complex IQ; pass a complex array or [2, N] real I/Q"
            )
        rows = np.stack((iq.real, iq.imag))
    elif iq.shape[0] == 2:
        rows = iq
    else:
        raise SignalPolicyError(f"expected complex IQ or [2, N], got shape {iq.shape}")
    n = int(rows.shape[1])
    w = n // window
    if w < 1:
        raise SignalPolicyError(
            f"capture has {n} samples, shorter than one training window ({window}); "
            f"cannot form a native window"
        )
    out = np.empty((w, 2, window), dtype=np.float32)
    for i in range(w):
        sl = slice(i * window, (i + 1) * window)
        out[i, 0] = rows[0, sl]
        out[i, 1] = rows[1, sl]
    return out, n - w * window


def window_rms(windows: np.ndarray) -> np.ndarray:
    windows = np.asarray(windows, dtype=np.float32)
    return np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=(1, 2)))


def normalize_windows(windows: np.ndarray,
                      mode: str = DEFAULT_NORMALIZATION) -> Tuple[np.ndarray, np.ndarray]:
    """Scale each window to a fixed RMS.

    The dataset normalizes TOTAL power to RMS 0.7066 at every SNR, so matching the
    amplitude domain is correct and does not destroy the SNR signal: SNR survives as
    the ratio of signal energy to noise energy INSIDE the window, not as absolute
    scale. Measured: normalizing a capture 17 dB below the training reference recovers
    accuracy 0.2745 -> 0.6863 and macro F1 0.1258 -> 0.4891.

    mode "train_rms"   : every window to TRAIN_RECORD_RMS (default; measured equal to
                         per-capture and to per-capture-median-window normalization).
    mode "capture_rms" : the whole capture to one scale factor from its own median
                         window RMS, so relative levels between windows survive.
    mode "none"        : passthrough. Only defensible for data already in the training
                         domain. Measured to cost ~0.41 absolute accuracy otherwise.
    """
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim != 3 or windows.shape[1] != 2:
        raise SignalPolicyError(f"expected [W, 2, N], got shape {windows.shape}")
    if mode not in NORMALIZATIONS:
        raise SignalPolicyError(f"unknown normalization {mode!r}; expected one of {NORMALIZATIONS}")
    rms = window_rms(windows)
    if mode == "none":
        return windows, rms
    out = windows.copy()
    if mode == "train_rms":
        scale = np.where(rms > 1e-12, TRAIN_RECORD_RMS / np.maximum(rms, 1e-12), 0.0)
        out *= scale[:, None, None].astype(np.float32)
        return out, rms
    ref = float(np.median(rms))
    if ref <= 1e-12:
        return windows, rms
    out *= float(TRAIN_RECORD_RMS / ref)
    return out, rms


def dc_power_fraction(windows: np.ndarray) -> np.ndarray:
    """Fraction of each window's complex power that sits in its DC bin, in [0, 1].

    mean(mean(I)^2 + mean(Q)^2) / (mean(I^2) + mean(Q^2))
    """
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim != 3 or windows.shape[1] != 2:
        raise SignalPolicyError(f"expected [W, 2, N], got shape {windows.shape}")
    wi = windows.astype(np.float64)
    mean_i = wi[:, 0, :].mean(axis=1)
    mean_q = wi[:, 1, :].mean(axis=1)
    dc = mean_i ** 2 + mean_q ** 2
    power = (wi[:, 0, :] ** 2).mean(axis=1) + (wi[:, 1, :] ** 2).mean(axis=1)
    return dc / np.maximum(power, 1e-30)


def notch_dc(windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Remove each window's complex mean (its DC bin).

    Returns (notched_windows, dc_fraction_before) where dc_fraction_before is the
    fraction of each window's complex power that sat in its DC bin, in [0, 1].

    Safe because the training records have almost no DC to remove: applying this
    to 3,000 held-out training records changed the data by 0.012% in total squared
    energy, changed window RMS by 0.031%, and moved accuracy by +0.0013. Applying it
    to real captures is what makes them classifiable at all.
    """
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim != 3 or windows.shape[1] != 2:
        raise SignalPolicyError(f"expected [W, 2, N], got shape {windows.shape}")
    mean = windows.mean(axis=2)                       # [W, 2]
    frac = dc_power_fraction(windows)
    out = windows - mean[:, :, None].astype(np.float32)
    return out, frac


# ---------------------------------------------------------------- detection gate
def window_power_db(windows: np.ndarray) -> np.ndarray:
    """Signal power per window, in the same convention as the deployed scanner.

    ScannerWithModel.py computes `10*log10(mean(abs(iq)**2))` on COMPLEX IQ, which
    counts I and Q together. Doing the mean over the two real rows instead would be
    3 dB lower, so this must add them, not average them, or a threshold tuned against
    THRESHOLD_DB would silently mean something else.
    """
    windows = np.asarray(windows, dtype=np.float32)
    p = windows.astype(np.float64) ** 2
    return 10.0 * np.log10(p[:, 0].mean(axis=1) + p[:, 1].mean(axis=1) + 1e-12)


# Below this many windows the median of window powers is not a floor estimate at all:
# with one window the median equals that window, so no window can ever be above the
# floor and the energy judgement reports "nothing here" for a capture that plainly
# contains a signal. That was measured through the deployed /api/classify endpoint,
# where every single-window synthetic capture reported windows_above_floor 0.
MIN_WINDOWS_FOR_FLOOR = 8


def noise_floor_db(powers_db: np.ndarray,
                   fallback_db: float = MEASURED_RECEIVER_FLOOR_DB) -> Tuple[float, str]:
    """Estimate the receiver noise floor, and say which method produced it.

    With enough windows, the median window power adapts to the site, the antenna and
    the gain. With too few windows it degenerates (median of one value is that value,
    so nothing is ever above it), so a fallback measured on this host is used instead
    and the record says so rather than pretending the estimate was local.

    Returns (floor_db, source) where source is "capture_median" or "host_measured".
    """
    powers_db = np.asarray(powers_db, dtype=np.float64)
    if powers_db.size == 0:
        raise SignalPolicyError("no windows to estimate a noise floor from")
    if powers_db.size >= MIN_WINDOWS_FOR_FLOOR:
        return float(np.median(powers_db)), "capture_median"
    return float(fallback_db), "host_measured"


def windows_above_floor(powers_db: np.ndarray,
                        floor_db: float,
                        margin_db: float = DETECTION_MARGIN_DB) -> np.ndarray:
    """Boolean mask of windows carrying power this far above the floor.

    Replaces `power > THRESHOLD_DB` with a threshold relative to the floor of the same
    capture. A fixed -50 dB constant sits below this host's measured -36 dB floor and
    selected 100% of windows. The 4,235 Taranis lines in dronedetect.log needed both
    this no-op gate and a label array naming index 4 "Taranis": the model was
    rejecting background correctly and the displayed label was wrong.

    The floor is passed in, not recomputed here, so the caller's stated floor and the
    mask actually agree.
    """
    return np.asarray(powers_db) > floor_db + margin_db


def select_windows(prep: Mapping[str, object],
                   gate_selection: bool = GATE_WINDOW_SELECTION) -> Tuple[np.ndarray, int]:
    """Return the windows that should be classified, and how many that is.

    Default does NOT filter on power: see GATE_WINDOW_SELECTION above for the
    measurement. The keep_mask is still returned by prepare_capture so a caller can
    report how many windows carried energy above the floor without letting that
    number decide what the model gets to see.
    """
    windows = np.asarray(prep["windows"], dtype=np.float32)
    keep = np.asarray(prep["keep_mask"], dtype=bool)
    if gate_selection and keep.any():
        sel = windows[keep]
        return sel, int(sel.shape[0])
    return windows, int(windows.shape[0])


# ---------------------------------------------------------------- aggregation
def aggregate_probabilities(probs: np.ndarray,
                            aggregation: str = DEFAULT_AGGREGATION,
                            num_classes: Optional[int] = None) -> Dict[str, object]:
    """Combine per-window class probabilities into one decision for the capture.

    aggregation "mean_prob"   : average the probability vectors, take the argmax.
                                Measured best: accuracy 0.6961, background FP 0.000.
    aggregation "argmax_vote" : majority vote of per-window argmax. Nearly identical
                                (0.6961 / 0.6765), more transparent, noisier margins.
    aggregation "max_prob"    : take the most confident window. UNSAFE and retained
                                only so a caller cannot reach it by accident: one
                                confident window overrides 169 dissenting windows,
                                measured background FP rate 0.731-0.769.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2:
        raise SignalPolicyError(f"expected [W, C] probabilities, got shape {probs.shape}")
    if aggregation not in AGGREGATIONS:
        raise SignalPolicyError(f"unknown aggregation {aggregation!r}; expected one of {AGGREGATIONS}")
    w, c = probs.shape
    if num_classes is not None and num_classes != c:
        raise SignalPolicyError(
            f"probability matrix has {c} classes but the bound model has {num_classes}"
        )
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        raise SignalPolicyError("rows are not probability distributions (must sum to 1)")

    if aggregation == "max_prob":
        pooled = probs.max(axis=0)
    elif aggregation == "argmax_vote":
        counts = np.bincount(probs.argmax(axis=1), minlength=c).astype(np.float64)
        pooled = counts / counts.sum()
    else:
        pooled = probs.mean(axis=0)

    order = np.argsort(pooled)[::-1]
    top = int(order[0])
    second = int(order[1]) if c > 1 else -1
    p1 = float(pooled[top])
    p2 = float(pooled[second]) if second >= 0 else 0.0
    per_window = probs.argmax(axis=1)
    agreement = float(np.mean(per_window == top))
    return {
        "class_idx": top,
        "p1": round(p1, 6),
        "p2": round(p2, 6),
        "margin": round(p1 - p2, 6),
        "aggregation": aggregation,
        "windows": int(w),
        "window_agreement": round(agreement, 4),
        "max_window_p1": round(float(probs.max()), 6),
        "mean_window_p1": round(float(probs.max(axis=1).mean()), 6),
        "runner_up_idx": second,
        "pooled": [round(float(v), 6) for v in pooled],
    }


def confirm(decision: Mapping[str, object], confidence_min: float, margin_min: float) -> bool:
    """Apply the operator's confidence gate to an aggregated decision.

    Gate thresholds are applied to the POOLED statistics, not to a single window.
    Measured on 170-window captures at confidence_min=0.90 / margin_min=0.50: mean_prob
    yields 17 gated detections with 0 of them background; single-window classification
    yields 17 gated detections with 26 background detections in the same capture set,
    i.e. the same gate lets through far more background when it is applied per window.
    """
    return bool(decision["p1"] >= confidence_min and decision["margin"] >= margin_min)


# ---------------------------------------------------------------- dataset validation
def verify_dataset(path: str,
                   expected_window: int = TRAIN_WINDOW_SAMPLES,
                   expected_rms: float = TRAIN_RECORD_RMS,
                   tolerance: float = TRAIN_RECORD_RMS_TOLERANCE,
                   probe: int = 8192) -> Dict[str, object]:
    """Recompute the training-domain constants from the shipped dataset.

    Fails loudly if the tensor is not what the policy assumes, so the policy can never
    quietly drift away from the data it was measured on.
    """
    import torch

    ds = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    for key in ("x_iq", "y"):
        if key not in ds:
            raise SignalPolicyError(f"dataset {path} is missing tensor {key!r}")
    x = ds["x_iq"]
    if x.ndim != 3 or x.shape[1] != 2:
        raise SignalPolicyError(f"x_iq has unexpected shape {tuple(x.shape)}, expected [N, 2, T]")
    n = int(x.shape[0])
    t = int(x.shape[2])
    if t != expected_window:
        raise SignalPolicyError(
            f"dataset records are {t} complex samples but the policy is built for "
            f"{expected_window}; the policy must be re-measured before use"
        )
    rng = np.random.default_rng(20261129)
    idx = rng.choice(n, size=min(probe, n), replace=False)
    probe_arr = np.asarray(x[torch.from_numpy(np.sort(idx))].to(torch.float32))
    rms = np.sqrt(np.mean(probe_arr.astype(np.float64) ** 2, axis=(1, 2)))
    med = float(np.median(rms))
    if abs(med - expected_rms) > tolerance * expected_rms:
        raise SignalPolicyError(
            f"measured median record RMS {med:.6f} differs from the policy reference "
            f"{expected_rms:.6f} by more than {tolerance:.0%}; the amplitude policy is invalid"
        )
    out = {
        "records": n,
        "record_len_complex_samples": t,
        "record_len_ms_at_train_rate": round(t / TRAIN_SAMPLE_RATE_HZ * 1000.0, 4),
        "probed": int(probe_arr.shape[0]),
        "median_record_rms": round(med, 6),
        "rms_p10": round(float(np.quantile(rms, 0.10)), 6),
        "rms_p90": round(float(np.quantile(rms, 0.90)), 6),
        "train_record_rms_reference": expected_rms,
        "snr_labels_present": "snr" in ds,
    }
    if "snr" in ds:
        snr = ds["snr"].numpy().astype(int)
        # Sample randomly within each SNR group. The dataset is ordered by class and
        # SNR, so taking the first records of a group biases the RMS toward whichever
        # class appears first.
        med_by_snr = {}
        pick = np.random.default_rng(20261129)
        for s in sorted({int(v) for v in snr}):
            group = np.where(snr == s)[0]
            rows = torch.from_numpy(
                np.sort(pick.choice(group, size=min(256, group.size), replace=False))
            )
            chunk = np.asarray(x[rows].to(torch.float32)).astype(np.float64)
            med_by_snr[s] = round(float(np.median(np.sqrt(np.mean(chunk ** 2, axis=(1, 2))))), 6)
        vals = list(med_by_snr.values())
        out["snr_range_db"] = [int(min(snr)), int(max(snr))]
        out["median_rms_across_snr_min"] = round(min(vals), 6)
        out["median_rms_across_snr_max"] = round(max(vals), 6)
        out["total_power_normalized_regardless_of_snr"] = bool(
            max(vals) / max(min(vals), 1e-12) < 1.35
        )
    return out


# ---------------------------------------------------------------- full prepare step
def prepare_capture(iq: np.ndarray,
                    capture_rate_hz: float,
                    aggregation: str = DEFAULT_AGGREGATION,
                    normalization: str = DEFAULT_NORMALIZATION,
                    detection_margin_db: float = DETECTION_MARGIN_DB,
                    notch: bool = DEFAULT_NOTCH_DC) -> Dict[str, object]:
    """Capture -> train-domain windows, plus everything needed to report the transform.

    Order matters and is deliberate:
      resample to the training rate -> split into training-length windows ->
      notch DC -> normalize amplitude -> gate on captured power.

    Notch before normalize, not after. With the measured per-window DC ratio of ~0.95,
    the DC term supplies almost all of a quiet window's RMS. Normalizing first would
    scale the whole window -- signal included -- to the training RMS and leave the
    actual emission at roughly a third of the intended amplitude.

    The gate is computed on the power as captured, because "something is radiating
    here" is a statement about the received power, not about the DC-corrected window.

    Returns windows shaped [W, 2, TRAIN_WINDOW_SAMPLES] ready for the model, and a
    record of what was done so a log line or an API response can state it.
    """
    if aggregation not in SAFE_AGGREGATIONS:
        raise SignalPolicyError(
            f"aggregation {aggregation!r} is not permitted for live classification: a "
            f"single confident window would override every dissenting window"
        )
    iq = np.asarray(iq)
    raw_samples = int(iq.shape[-1]) if iq.ndim > 1 else int(iq.size)
    raw_rms = float(np.sqrt(np.mean(np.abs(iq.astype(np.complex128) if np.iscomplexobj(iq) else iq.astype(np.float64)) ** 2)))

    resampled_rate = float(capture_rate_hz)
    work = iq
    if capture_rate_hz != TRAIN_SAMPLE_RATE_HZ:
        work, resampled_rate = resample_to_train_rate(iq, capture_rate_hz)

    windows, dropped = native_windows(work)
    as_captured = windows.copy()   # kept for reporting; nothing downstream mutates it

    # Captured power, before anything is removed from the window.
    powers = window_power_db(windows)
    floor, floor_source = noise_floor_db(powers)
    keep = windows_above_floor(powers, floor, detection_margin_db)

    # Measured whether or not it is removed: a record that reported dc_fraction 0.0
    # for an unnotched capture would hide the very defect this exists to correct.
    dc_ratio = dc_power_fraction(windows)
    if notch:
        windows = notch_dc(windows)[0]

    norm_windows, rms = normalize_windows(windows, normalization)

    return {
        "windows": norm_windows,
        "windows_as_captured": as_captured,
        "record": {
            "policy_id": POLICY_ID,
            "policy_version": POLICY_VERSION,
            "capture_rate_hz": int(capture_rate_hz),
            "capture_complex_samples": raw_samples,
            "capture_rms": round(raw_rms, 6),
            "resampled_to_rate_hz": int(resampled_rate),
            "resampled_complex_samples": int(work.shape[-1] if work.ndim > 1 else work.size),
            "train_window_samples": TRAIN_WINDOW_SAMPLES,
            "windows": int(windows.shape[0]),
            "dropped_partial_samples": int(dropped),
            "notch_dc": bool(notch),
            "dc_fraction_median": round(float(np.median(dc_ratio)), 6) if dc_ratio.size else 0.0,
            "dc_fraction_max": round(float(dc_ratio.max()), 6) if dc_ratio.size else 0.0,
            "windows_with_dc_above_training_p99": int(
                (dc_ratio > MEASURED_TRAINING_DC_FRACTION_P99).sum()),
            "training_dc_fraction_p99": MEASURED_TRAINING_DC_FRACTION_P99,
            "normalization": normalization,
            "train_record_rms": TRAIN_RECORD_RMS,
            "window_rms_before_normalization": [round(float(v), 6) for v in rms[:8]],
            "noise_floor_db": round(floor, 3),
            "noise_floor_source": floor_source,
            "detection_margin_db": detection_margin_db,
            "windows_above_floor": int(keep.sum()),
            "floor_estimate_reliable": floor_source == "capture_median",
            "aggregation": aggregation,
        },
        "keep_mask": keep,
        "noise_floor_db": floor,
        "noise_floor_source": floor_source,
        "dc_fraction": dc_ratio,
    }
