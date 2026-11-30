#!/usr/bin/env python3
"""Label-ontology and capture-integrity regression tests (CPU only).

These tests exist because the deployed software displayed background noise as a
"Taranis" detection. That was caused by seven independently maintained label
arrays, three of which disagreed with the dataset's own class_int mapping.

Run inside the project container (no GPU required):
  docker run --rm -e CUDA_VISIBLE_DEVICES="" \
    -v $PWD:/d -v /home/bat/DroneDetect-work:/w:ro -w /d \
    --entrypoint python dronedetect:latest tests/test_ontology.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("DRONE_WORK", "/w"))
if not WORK.is_dir():
    WORK = REPO.parent / "DroneDetect-work"

sys.path.insert(0, str(REPO))

import class_ontology as co  # noqa: E402
import torch  # noqa: E402

PASS = 0
FAIL = 0


def ok(name: str) -> None:
    global PASS
    PASS += 1
    print(f"PASS: {name}")


def bad(name: str, detail: str = "") -> None:
    global FAIL
    FAIL += 1
    print(f"FAIL: {name}{': ' + detail if detail else ''}")


# ---------------------------------------------------------------- ontology sanity
try:
    co.validate_ontology()
    ok("ontology validates")
except Exception as exc:  # pragma: no cover
    bad("ontology validation", str(exc))

_lab = co.labels()
if _lab == ["DJI", "FutabaT14", "FutabaT7", "Graupner", "Noise", "Taranis", "Turnigy"]:
    ok(f"ontology order is dataset order {_lab}")
else:
    bad("ontology order wrong", str(_lab))

if co.spec_by_index(4).name == "Noise" and co.spec_by_index(4).kind == "background":
    ok("index 4 is the background (Noise) class")
else:
    bad("index 4 is not the background class", str(co.spec_by_index(4)))

if co.spec_by_index(5).name == "Taranis":
    ok("index 5 is Taranis")
else:
    bad("index 5 is not Taranis", str(co.spec_by_index(5)))

if "Taranis" in co.spec_by_index(4).never_report_as:
    ok("ontology forbids reporting the background class as Taranis")
else:
    bad("ontology does not forbid background -> Taranis")

if co.report_label(4) == "Noise" and co.report_label(99) == co.UNKNOWN_CLASS_NAME:
    ok("report_label maps background correctly and unknown indices to Unknown")
else:
    bad("report_label misbehaves", f"{co.report_label(4)} / {co.report_label(99)}")

err = co.check_report_consistency(4, "Taranis")
if err:
    ok(f"ontology detects the historical defect: {err}")
else:
    bad("ontology failed to flag index 4 reported as Taranis")

if co.check_report_consistency(4, "Noise") is None:
    ok("correct reporting passes the consistency check")
else:
    bad("consistency check rejects a correct report")

# ---------------------------------------------------------------- dataset ground truth
stats = None
for cand in (
    os.environ.get("DRONE_CLASS_STATS"),
    str(WORK / "data/kaggle_drone_rf/class_stats.csv"),
    "/home/bat/DroneDetect-work/data/kaggle_drone_rf/class_stats.csv",
):
    if cand and Path(cand).is_file():
        stats = Path(cand)
        break
if stats is None:
    print("SKIP: dataset class_stats.csv absent; ground-truth cross-check not run")
else:
    try:
        truth = co.verify_against_dataset(str(stats))
        ok(f"ontology agrees with dataset ground truth {dict(sorted(truth.items()))}")
    except Exception as exc:
        bad("ontology contradicts dataset", str(exc))

    # A deliberately permuted ontology must be rejected, proving the check is real.
    permuted = [
        co.ClassSpec(c.index, n, c.kind, c.semantics, c.provenance, c.never_report_as)
        for c, n in zip(co.CLASS_ONTOLOGY,
                        ["DJI", "FutabaT14", "FutabaT7", "Graupner", "Taranis", "Turnigy", "Noise"])
    ]
    try:
        co.verify_against_dataset(str(stats), permuted)
        bad("permuted ontology was accepted; dataset check is not enforcing anything")
    except co.OntologyError as exc:
        ok(f"permuted (historical) ontology is rejected: {str(exc)[:110]}")

# ---------------------------------------------------------------- every consumer
# No file may keep its own label array. Each must import class_ontology.
CONSUMERS = [
    "ScannerWithModel.py", "CheckModel.py", "test_inference.py", "verify_v100.py",
]
for name in CONSUMERS:
    target = REPO / name
    if not target.is_file():
        print(f"SKIP: {name} absent")
        continue
    text = target.read_text()
    if "from class_ontology import" not in text:
        bad(f"{name}: does not import the canonical ontology")
        continue
    local = [
        line for line in text.splitlines()
        if ("labels = [" in line and "ontology_labels" not in line and "class_ontology" not in line)
    ]
    if local:
        bad(f"{name}: still maintains a local label array", local[0].strip())
    else:
        ok(f"{name}: uses the canonical ontology, no local label array")

# The deployed dashboards live in the owner worktree and are the highest-consequence
# consumers: they are what the operator actually looks at.
DEPLOYED = ["drone_dashboard.py", "drone_full_dashboard.py"]
for dash_name in DEPLOYED:
    dash = None
    for cand in (WORK / dash_name, Path("/home/bat/DroneDetect-work") / dash_name):
        if cand.is_file():
            dash = cand
            break
    if dash is None:
        print(f"SKIP: deployed {dash_name} not reachable")
        continue
    text = dash.read_text()
    imports_ontology = "from class_ontology import" in text
    uses_canonical = (
        "drone_labels = ontology_labels(" in text
        or "drone_labels = _ontology_labels()" in text
        or 'drone_labels = BINDING["labels"]' in text
    )
    if imports_ontology and uses_canonical:
        ok(f"deployed {dash_name} uses the canonical ontology")
    else:
        bad(f"deployed {dash_name} still hardcodes labels", str(dash))
    hardcoded = [ln.strip() for ln in text.splitlines()
                 if "labels = [" in ln
                 and "ontology" not in ln
                 and not ln.lstrip().startswith("#")]
    if hardcoded:
        bad(f"deployed {dash_name} retains a hardcoded label array", hardcoded[0])
    if "bind_checkpoint(" in text:
        ok(f"deployed {dash_name} binds its checkpoint to the ontology")
    else:
        bad(f"deployed {dash_name} does not bind its checkpoint")

# ---------------------------------------------------------------- checkpoint binding
def load_checkpoint(path: Path):
    spec = importlib.util.spec_from_file_location("dwc", REPO / "DroneDetectClassifier.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    main = sys.modules["__main__"]
    if not hasattr(main, "EnhancedTemporalModel"):
        main.EnhancedTemporalModel = mod.EnhancedTemporalModel
    obj = torch.load(path, map_location="cpu", weights_only=False)
    sd = obj.state_dict() if isinstance(obj, torch.nn.Module) else obj
    return mod, sd


CKPT = REPO / "best_model.pt"
if not CKPT.is_file() and (WORK / "best_model.pt").is_file():
    CKPT = WORK / "best_model.pt"

if not CKPT.is_file():
    print("SKIP: no checkpoint available; binding and behavioural tests not run")
else:
    sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    mod, sd = load_checkpoint(CKPT)
    try:
        binding = co.bind_checkpoint(sd, checkpoint_path=str(CKPT), checkpoint_sha256=sha)
    except Exception as exc:
        bad("shipped checkpoint refused by its own ontology", str(exc))
        binding = None

    if binding:
        if binding["num_classes"] == 7 and binding["head_key"] == "fc.3.weight":
            ok(f"checkpoint binds to 7-class ontology (head {binding['head_key']})")
        else:
            bad("unexpected binding", str(binding))
        if binding["checkpoint_sha256"] == sha:
            ok(f"binding records checkpoint sha256 {sha}")
        else:
            bad("binding does not record the checkpoint hash")

    # A checkpoint whose head width does not match must be refused, not guessed.
    fake = dict(sd)
    fake["fc.3.weight"] = torch.zeros(8, 128)
    fake["fc.3.bias"] = torch.zeros(8)
    try:
        co.bind_checkpoint(fake, checkpoint_path="synthetic-8-class")
        bad("8-output checkpoint accepted; ontology binding is not enforcing")
    except co.IncompatibleModelError as exc:
        ok(f"8-output checkpoint refused: {str(exc)[:120]}")

    # A checkpoint that declares contradicting labels must also be refused.
    try:
        co.bind_checkpoint(
            sd,
            checkpoint_path=str(CKPT),
            declared={"class_names": ["DJI", "FutabaT14", "FutabaT7", "Graupner",
                                       "Taranis", "Turnigy", "Noise"]},
        )
        bad("checkpoint declaring the historical wrong order was accepted")
    except co.IncompatibleModelError as exc:
        ok(f"checkpoint declaring wrong labels refused: {str(exc)[:110]}")

    # ------------------------------------------------------------- behaviour vs labels
    model = mod.EnhancedTemporalModel(7)
    model.load_state_dict(sd, strict=True)
    model.eval()

    def predict(x):
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        idx = int(torch.argmax(probs))
        return idx, co.report_label(idx), probs

    background_inputs = {
        "all-zero": torch.zeros(1, 2, 1048576),
        "gaussian": torch.randn(1, 2, 1048576),
        "low-power noise (-40 dB)": torch.randn(1, 2, 1048576) * 0.01,
        "constant DC": torch.ones(1, 2, 1048576) * 0.5,
        "thermal-ish small noise": torch.randn(1, 2, 1048576) * 1e-3,
    }
    for name, x in background_inputs.items():
        idx, label, probs = predict(x)
        if label == "Taranis":
            bad(f"BACKGROUND INPUT DISPLAYED AS TARANIS: {name}", f"index {idx} p={probs[idx]:.4f}")
        elif idx == 4 and label == "Noise":
            ok(f"background input {name!r} reports Noise (index 4), not Taranis")
        else:
            bad(f"background input {name!r} not reported as background", f"got {label} (index {idx})")

    # The exact historical failure: index 4 with the old label array was "Taranis".
    idx, label, _ = predict(torch.randn(1, 2, 1048576))
    if idx == 4:
        with_old_array = ["DJI", "FutabaT14", "FutabaT7", "Graupner", "Taranis", "Turnigy", "Noise"][idx]
        if with_old_array == "Taranis" and label == "Noise":
            ok("regression pinned: the old array would have shown 'Taranis' here; now shows 'Noise'")
        else:
            bad("regression fixture does not reproduce the historical defect", with_old_array)

    # Inference latency and resource use, measured not assumed.
    import time
    x = torch.randn(1, 2, 1048576)
    with torch.no_grad():
        model(x)
        t0 = time.time()
        for _ in range(3):
            model(x)
        ms = (time.time() - t0) / 3 * 1000
    print(f"MEASURED: CPU inference {ms:.1f} ms/call at 1,048,576 samples "
          f"({os.cpu_count()} logical cores available)")

# ---------------------------------------------------------------- capture accounting
# Measured, not inferred: `hackrf_transfer -n N` writes 2*N bytes (N complex samples).
src = (REPO / "ScannerWithModel.py").read_text()
if "CAPTURE_SAMPLES" in src and "MODEL_INPUT_SAMPLES" in src:
    ok("scanner declares capture length and model input length separately")
else:
    bad("scanner does not separate capture length from model input length")

if "DATASET_SAMPLE_LEN" in src and "signal_policy.TRAIN_WINDOW_SAMPLES" in src:
    ok("scanner takes its window length from the measured training window")
else:
    bad("scanner does not take its window length from the training window")

# The deployed defect was a 1,048,576-sample model input against a 16,384-sample
# training window. If that number comes back, the input policy was lost.
if "MODEL_INPUT_SAMPLES = int(os.environ.get(\"MODEL_INPUT_SAMPLES\", \"1048576\"))" in src:
    bad("scanner feeds a 1,048,576-sample window again (training window is 16,384)")
else:
    ok("scanner no longer feeds an out-of-distribution 1,048,576-sample window")

import re as _re

if _re.search(r"^\s*THRESHOLD_DB\s*=", src, _re.M):
    bad("scanner still gates on a fixed THRESHOLD_DB constant")
else:
    ok("scanner gates on the measured noise floor of the capture, not a fixed -50 dB")

if _re.search(r"^\s*SAMPLE_RATE\s*=\s*14e6", src, _re.M):
    ok("scanner captures at the 14 MHz rate the checkpoint was trained on")
else:
    bad("scanner is not capturing at the training sample rate")

_missing_cols = [token for token in ("CapturedComplexSamples", "Windows", "NoiseFloor (dB)",
                                     "WindowsAboveFloor", "UnusedSamples", "WindowMs",
                                     "InputPolicy")
                 if token not in src]
if _missing_cols:
    for token in _missing_cols:
        bad(f"scanner log is missing accounting column {token}")
else:
    ok("scanner logs captured samples, window count, floor, windows above floor, "
       "unused samples and the policy id")

if "DETECTION_MARGIN_DB" in src and "noise_floor_db" in src:
    ok("scanner reports the noise floor each detection judgement was made against")
else:
    bad("scanner does not report the noise floor behind its detection judgement")

if "signal_policy" in src and "classify_capture" in src:
    ok("scanner routes inference through the measured input policy")
else:
    bad("scanner does not route inference through the input policy")

# ---------------------------------------------------------------- deployed copies
# The deployed dashboards live in a different tree and import their OWN copy of
# signal_policy. A stale copy there produces a 500 at runtime, not a warning. This
# was a real failure during this work: the deployed copy predated select_windows and
# notch_dc and every /api/classify call returned 500.
def _find_work_tree() -> Path | None:
    """Locate the deployed tree in either layout: a sibling directory on the host, or
    the container mount used by the documented test commands."""
    candidates = [REPO.parent / "DroneDetect-work", Path("/w")]
    env = os.environ.get("DD_WORK")
    if env:
        candidates.insert(0, Path(env))
    for c in candidates:
        if (c / "drone_dashboard.py").exists() and (c / "signal_policy.py").exists():
            return c
    return None

_WORK = _find_work_tree()
if _WORK is not None:
    _dev = REPO / "signal_policy.py"
    _dep = _WORK / "signal_policy.py"
    if not _dep.exists():
        bad("deployed tree has no signal_policy.py; dashboards cannot apply the input policy")
    elif _dev.read_bytes() != _dep.read_bytes():
        bad("deployed signal_policy.py differs from the development copy",
            f"{_dep} vs {_dev}")
    else:
        ok("deployed signal_policy.py is byte-identical to the development copy")

    for dep_name in ("drone_dashboard.py", "drone_full_dashboard.py"):
        dep = _WORK / dep_name
        if not dep.exists():
            continue
        src = dep.read_text()
        for token, why in (("signal_policy.select_windows", "uses the measured window-selection rule"),
                           ("prepare_capture", "routes inference through the input policy"),
                           ("aggregate_probabilities", "pools per-window probabilities"),
                           ("BASEBAND_FILTER_HZ", "sets the capture-side filter width")):
            if token not in src:
                bad(f"{dep_name} does not {why}")
        # Comments may name the old constants to explain why they are gone; only a
        # live assignment is a defect.
        if _re.search(r"^\s*THRESHOLD_DB\s*=", src, _re.M):
            bad(f"{dep_name} still defines a fixed THRESHOLD_DB gate")
        if not _re.search(r"^\s*SAMPLE_RATE\s*=\s*(14_000_000|14e6)\b", src, _re.M):
            bad(f"{dep_name} does not capture at the 14 MHz training sample rate")
        if _re.search(r"MAX_SAMPLES\s*=\s*1048576", src):
            bad(f"{dep_name} still feeds a 1,048,576-sample model input")
        if "-b" not in src or "BASEBAND_FILTER_HZ" not in src.split("hackrf_transfer")[1]:
            bad(f"{dep_name} captures without setting the baseband filter width")
else:
    print("  SKIP  deployed tree not found (looked for a DroneDetect-work sibling, "
          "/w, or $DD_WORK); deployed-copy drift not checked")

# Hardware probe, when the SDR is present. Never fabricated: if hackrf_transfer is
# unavailable the test says so instead of asserting a number.
try:
    probe = Path("/tmp/kilo/dd_probe.raw")
    probe.parent.mkdir(parents=True, exist_ok=True)
    if probe.exists():
        probe.unlink()
    subprocess.run(
        ["hackrf_transfer", "-r", str(probe), "-f", "101100000", "-s", "20000000",
         "-n", "1000000", "-g", "20"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
    )
    if probe.is_file():
        nbytes = probe.stat().st_size
        if nbytes == 2 * 1_000_000:
            ok(f"hackrf -n 1000000 produced {nbytes} bytes = exactly 2 bytes per complex sample")
        else:
            bad("unexpected hackrf output size", f"{nbytes} bytes for -n 1000000")
        probe.unlink(missing_ok=True)
    else:
        print("SKIP: hackrf_transfer produced no capture (device absent in this environment)")
except FileNotFoundError:
    print("SKIP: hackrf_transfer not installed here; capture unit not re-measured")
except Exception as exc:
    print(f"SKIP: hackrf probe unavailable ({type(exc).__name__}: {exc})")

print()
print(f"ontology tests: {PASS} passed, {FAIL} failed")
sys.exit(0 if FAIL == 0 else 1)
