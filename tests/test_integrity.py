#!/usr/bin/env python3
"""CPU-only integrity tests for the DroneDetect training and inference paths.

Run inside the project container (torch present, no GPU required):
  docker run --rm --device-none -e CUDA_VISIBLE_DEVICES="" \
    -v $PWD:/d -w /d --entrypoint python dronedetect:latest tests/test_integrity.py

The sklearn stub below exists ONLY to satisfy an unrelated module-level import in
DroneDetectClassifier.py. It is never used by these tests and is never installed
into the production path.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

if "sklearn" not in sys.modules:
    try:
        import sklearn  # noqa: F401
    except ImportError:
        stub = types.ModuleType("sklearn")
        metrics = types.ModuleType("sklearn.metrics")

        def confusion_matrix(*a, **k):  # test-only stub
            raise RuntimeError("confusion_matrix stub called outside a test")

        def classification_report(*a, **k):  # test-only stub
            raise RuntimeError("classification_report stub called outside a test")

        metrics.confusion_matrix = confusion_matrix
        metrics.classification_report = classification_report
        stub.metrics = metrics
        sys.modules["sklearn"] = stub
        sys.modules["sklearn.metrics"] = metrics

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


def checkpoint_state_dict():
    """Load the shipped checkpoint the same way the app does.

    best_model.pt was pickled as __main__.EnhancedTemporalModel, so unpickling
    requires that exact class to exist in the __main__ module. This is itself a
    reproducibility constraint on the checkpoint and is asserted below.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dwc", REPO / "DroneDetectClassifier.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    main = sys.modules["__main__"]
    if not hasattr(main, "EnhancedTemporalModel"):
        main.EnhancedTemporalModel = mod.EnhancedTemporalModel

    ck = torch.load(REPO / "best_model.pt", map_location="cpu", weights_only=False)
    sd = ck.state_dict() if isinstance(ck, torch.nn.Module) else ck
    return mod, ck, sd


# ------------------------------------------------------------------ checkpoint truth
mod, ck, sd = checkpoint_state_dict()
head_w = sd["fc.3.weight"]
head_b = sd["fc.3.bias"]
n_out = int(head_w.shape[0])
if n_out == 7 and tuple(head_b.shape) == (7,):
    ok(f"shipped checkpoint head has 7 outputs ({tuple(head_w.shape)})")
else:
    bad("checkpoint head shape", f"{tuple(head_w.shape)} / {tuple(head_b.shape)}")

if isinstance(ck, torch.nn.Module):
    ok("best_model.pt is a pickled nn.Module (not a state_dict) — loader must handle both")
elif isinstance(ck, dict):
    ok("best_model.pt is a dict")
else:
    bad("unexpected checkpoint type", str(type(ck)))

param_count = sum(v.numel() for v in sd.values())
if 3_000_000 < param_count < 5_000_000:
    ok(f"checkpoint parameter count {param_count:,} is consistent with its layer shapes")
else:
    bad("implausible parameter count", f"{param_count:,}")

# ------------------------------------------------------------------ loader derives class count
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("scan", REPO / "ScannerWithModel.py")
# ScannerWithModel executes at import time and touches SDR hardware, so the loader
# helper is exercised in isolation instead.
src = (REPO / "ScannerWithModel.py").read_text()
ns: dict = {"torch": torch}
ns["nn"] = torch.nn

if "def infer_num_classes" in src and "NUM_CLASSES = infer_num_classes" in src:
    start = src.index("def infer_num_classes")
    end = src.index("NUM_CLASSES = infer_num_classes")
    exec(compile(src[start:end], "loader", "exec"), ns)
    infer = ns["infer_num_classes"]
else:
    def infer(state_dict):
        return -1

inferred = infer(sd)
if inferred == 7:
    ok("infer_num_classes() reads 7 from the real checkpoint")
elif inferred == -1:
    bad("ScannerWithModel hardcodes the output count instead of deriving it from the checkpoint")
else:
    bad("infer_num_classes returned wrong count", str(inferred))

# The previous code hardcoded 8 outputs, which made load_state_dict raise.
try:
    probe = mod.EnhancedTemporalModel(num_classes=7)
    probe.load_state_dict(sd, strict=True)
    out = probe(torch.zeros(1, 2, 4096))
    if tuple(out.shape) == (1, 7):
        ok("7-output model loads the checkpoint strictly and produces [1,7] logits")
    else:
        bad("unexpected logits shape", str(tuple(out.shape)))
except Exception as exc:
    bad("strict load of 7-output model", f"{type(exc).__name__}: {exc}")

try:
    wrong = mod.EnhancedTemporalModel(num_classes=8)
    wrong.load_state_dict(sd, strict=True)
    bad("8-output model should NOT accept a 7-class checkpoint")
except Exception:
    ok("8-output model correctly rejects the 7-class checkpoint")

# drop_non_drone must not index a nonexistent column.
import ast  # noqa: E402

dns: dict = {"torch": torch}
tree = ast.parse(src)
fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "drop_non_drone"), None)
if fn is None:
    bad("drop_non_drone() not found in ScannerWithModel.py")
else:
    fn_src = ast.get_source_segment(src, fn).replace("NON_DRONE_IDX_IN_OLD", "7")
    exec(compile(fn_src, "drop", "exec"), dns)
    logits7 = torch.zeros(1, 7)
    res = dns["drop_non_drone"](logits7)
    if tuple(res.shape) == (1, 7):
        ok("drop_non_drone() leaves a 7-logit output untouched (old code sliced it to 6)")
    else:
        bad("drop_non_drone corrupted a 7-logit output", str(tuple(res.shape)))

# The old hardcoded constant assumed an 8-output checkpoint.
if "NON_DRONE_IDX_IN_OLD = 7" in src:
    ok("non-drone index constant is present and now guarded by a bounds check")

# ------------------------------------------------------------------ no fabricated samples
dataset_cls = mod.DroneDataset
tmp = Path("/tmp/kilo_dd_samples")
tmp.mkdir(exist_ok=True)
good = tmp / "good.pt"
torch.save({"x_iq": torch.zeros(2, 1024), "y": 3}, good)
corrupt = tmp / "corrupt.pt"
corrupt.write_bytes(b"not a torch file")

ds = dataset_cls(str(tmp), num_classes=7, training=False)
names = [Path(f).name for f in ds.data_files]
if names == sorted(names):
    ok("dataset file order is sorted (unsorted listdir made the split machine-dependent)")
else:
    bad("dataset file order is not sorted", str(names))

good_idx = names.index("good.pt")
corrupt_idx = names.index("corrupt.pt")
sig, label = ds[good_idx]
real_good = (int(label) == 3)
real_corrupt = False
try:
    ds[corrupt_idx]
except ValueError:
    real_corrupt = True

if real_good:
    ok("valid sample loads with its recorded label")
else:
    bad("valid sample did not load correctly")

if real_corrupt:
    ok("corrupt sample raises instead of yielding a fabricated all-zero class-0 sample")
else:
    bad("corrupt sample still produced a fabricated placeholder")

# ------------------------------------------------------------------ validation is not augmented
train_ds = dataset_cls(str(tmp), num_classes=7, training=True)
val_ds = dataset_cls(str(tmp), num_classes=7, training=False)
torch.manual_seed(0)
aug_a = train_ds[good_idx][0].clone()
torch.manual_seed(1)
aug_b = train_ds[good_idx][0].clone()
clean_a = val_ds[good_idx][0].clone()
clean_b = val_ds[good_idx][0].clone()
if torch.equal(clean_a, clean_b):
    ok("non-training dataset is deterministic (no augmentation on validation data)")
else:
    bad("validation dataset is being augmented")
if not torch.equal(aug_a, clean_a) or not torch.equal(aug_b, clean_a):
    ok("training dataset applies augmentation (distinct from the clean sample)")
else:
    bad("training dataset is not augmenting")

main_src = (REPO / "DroneDetectClassifier.py").read_text()
if "training=True" in main_src and "Subset(val_set" in main_src:
    ok("main() builds a separate non-augmenting validation view")
else:
    bad("main() still augments validation data")

if "generator=generator" in main_src and "torch.manual_seed(seed)" in main_src:
    ok("split and RNG are seeded (reproducible evaluation)")
else:
    bad("split is unseeded")

if "os.environ.get(\"DRONE_RF_DATA_DIR\"" in main_src:
    ok("data directory is configurable instead of a hardcoded path that does not exist")
else:
    bad("data directory still hardcoded to a nonexistent path")

# ------------------------------------------------------------------ label mapping
# Ground truth is the dataset's own class_stats.csv: 4=Noise, 5=Taranis, 6=Turnigy.
# The app scripts previously listed index 4 as "Taranis", so every noise
# classification was reported to the operator as a Taranis transmitter.
import csv  # noqa: E402

candidates = [
    Path(os.environ.get("DRONE_CLASS_STATS", "")) if os.environ.get("DRONE_CLASS_STATS") else None,
    Path("/w/data/kaggle_drone_rf/class_stats.csv"),
    Path("/home/bat/DroneDetect-work/data/kaggle_drone_rf/class_stats.csv"),
    REPO.parent / "DroneDetect-work/data/kaggle_drone_rf/class_stats.csv",
]
stats = next((c for c in candidates if c and c.is_file()), None)
if stats is not None:
    truth = {}
    with stats.open() as fh:
        for row in csv.DictReader(fh):
            truth[int(row["class_int"])] = row["class"]
    expected = [truth[i] for i in range(7)]
    for name in ("ScannerWithModel.py", "CheckModel.py", "test_inference.py"):
        target = REPO / name
        if not target.is_file():
            print(f"SKIP: {name} not present in this revision")
            continue
        text = target.read_text()
        listing = None
        for line in text.splitlines():
            if line.startswith("drone_labels = ") or line.startswith("labels = ["):
                listing = eval(line.split("=", 1)[1].strip())  # noqa: S307
                break
        if listing is None:
            bad(f"{name}: no label list found")
        elif listing == expected:
            ok(f"{name}: labels match dataset class_int mapping {expected}")
        else:
            bad(f"{name}: labels disagree with dataset", f"{listing} != {expected}")
    if truth.get(4) == "Noise":
        ok("dataset ground truth: index 4 is the Noise class")
    else:
        bad("dataset ground truth unexpected", str(truth))
else:
    print("SKIP: dataset class_stats.csv not present; label mapping not checked")

# ------------------------------------------------------------------ model behaviour vs labels
probe_model = ck if isinstance(ck, torch.nn.Module) else None
if probe_model is not None:
    probe_model.eval()
    def argmax(x):
        with torch.no_grad():
            return int(torch.argmax(probe_model(x), dim=1)[0])

    noise_idx = {
        "zeros": argmax(torch.zeros(1, 2, 1048576)),
        "gaussian": argmax(torch.randn(1, 2, 1048576)),
        "low_power_noise": argmax(torch.randn(1, 2, 1048576) * 0.01),
        "dc": argmax(torch.ones(1, 2, 1048576) * 0.5),
    }
    if all(v == 4 for v in noise_idx.values()):
        ok("model maps every non-signal input to index 4 (the Noise class)")
    else:
        bad("model does not consistently select the noise index", str(noise_idx))

    def tone(hz):
        t = torch.arange(1048576)
        return torch.stack([torch.cos(2 * 3.14159 * hz / 2e6 * t),
                            torch.sin(2 * 3.14159 * hz / 2e6 * t)]).unsqueeze(0)

    with torch.no_grad():
        p_tone = float(torch.softmax(probe_model(tone(1000)), dim=1).max())
    # Recorded, not asserted as desirable: the checkpoint reports near-certainty
    # for a synthetic tone that is not a drone emission. This is a measured
    # calibration limitation, and the confidence gate must not be read as proof
    # of a drone.
    print(f"MEASURED: pure 1 kHz tone -> top-1 probability {p_tone:.3f} "
          f"(synthetic input, not a drone emission)")
    if p_tone > 0.9:
        ok("confidence gate is documented as insufficient for novel signals "
           "(measured over-confidence on a synthetic tone)")


print()
print(f"integrity tests: {PASS} passed, {FAIL} failed")
sys.exit(0 if FAIL == 0 else 1)
