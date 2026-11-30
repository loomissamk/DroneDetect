#!/usr/bin/env python3
# class_ontology.py
# Canonical, versioned class ontology for DroneDetect.
#
# Every consumer (scanner, dashboards, checkers, tests) must import this module
# instead of keeping its own hardcoded label array. The repository previously
# carried seven independently maintained label lists, two of which disagreed
# with the dataset, so index 4 ("Noise") was displayed as "Taranis".
#
# Ground truth used to fix the mapping:
#   DroneDetect-work/data/kaggle_drone_rf/class_stats.csv   (class,class_int,count)
#   DroneDetect-work/train_v3.log                            (per-class training counts)
#   Kaggle "noisy-drone-rf-signal-classification" label set
#
# stdlib only. No new dependencies.

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ONTOLOGY_ID = "dronedetect-kaggle-rf-v1"
ONTOLOGY_VERSION = "1.0.0"

DATASET_NAME = "noisy-drone-rf-signal-classification"
DATASET_LOCAL_PATH = "data/kaggle_drone_rf"
DATASET_CLASS_STATS = "data/kaggle_drone_rf/class_stats.csv"


@dataclass(frozen=True)
class ClassSpec:
    index: int
    name: str
    # "emitter" = a real transmitter family, "background" = no emitter of interest.
    kind: str
    semantics: str
    provenance: str
    # Class families whose detections must never be presented as each other.
    # Background rejections are reported as background, never as an emitter.
    never_report_as: Tuple[str, ...] = ()


CLASS_ONTOLOGY: Tuple[ClassSpec, ...] = (
    ClassSpec(0, "DJI", "emitter",
              "wideband OFDM link (OcuSync/Lightbridge), 2.4/5.8 GHz",
              DATASET_NAME, ("Noise", "Unknown")),
    ClassSpec(1, "FutabaT14", "emitter",
              "2.4 GHz FHSS RC transmitter, T14SG",
              DATASET_NAME, ("Noise", "Unknown")),
    ClassSpec(2, "FutabaT7", "emitter",
              "2.4 GHz FHSS RC transmitter, T7",
              DATASET_NAME, ("Noise", "Unknown")),
    ClassSpec(3, "Graupner", "emitter",
              "2.4 GHz / 868 MHz FHSS RC transmitter",
              DATASET_NAME, ("Noise", "Unknown")),
    ClassSpec(4, "Noise", "background",
              "background/thermal/no-carrier: no emitter of interest detected",
              DATASET_NAME, ("Taranis", "Turnigy", "DJI", "FutabaT14", "FutabaT7", "Graupner")),
    ClassSpec(5, "Taranis", "emitter",
              "2.4 GHz FHSS RC transmitter, Taranis X9 series",
              DATASET_NAME, ("Noise", "Unknown")),
    ClassSpec(6, "Turnigy", "emitter",
              "2.4 GHz FHSS RC transmitter, Turnigy 9X/PL7",
              DATASET_NAME, ("Noise", "Unknown")),
)

NOISE_CLASS_NAME = "Noise"
UNKNOWN_CLASS_NAME = "Unknown"

# The shipped 7-class checkpoint's output head. bind_checkpoint() refuses any
# checkpoint whose head does not match, instead of guessing a label list.
MODEL_COMPAT_7_CLASS = {
    "num_classes": 7,
    "ontology_id": ONTOLOGY_ID,
    "ontology_version": ONTOLOGY_VERSION,
}


class OntologyError(ValueError):
    pass


class IncompatibleModelError(OntologyError):
    pass


def validate_ontology(ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> None:
    if not ontology:
        raise OntologyError("ontology is empty")
    indices = [c.index for c in ontology]
    names = [c.name for c in ontology]
    if len(set(indices)) != len(indices):
        raise OntologyError(f"duplicate class index in ontology: {indices}")
    if len(set(names)) != len(names):
        raise OntologyError(f"duplicate class name in ontology: {names}")
    expected = list(range(len(ontology)))
    if sorted(indices) != expected:
        raise OntologyError(f"class indices must be contiguous 0..{len(ontology)-1}, got {sorted(indices)}")
    for c in ontology:
        if not isinstance(c.index, int) or c.index < 0:
            raise OntologyError(f"class {c.name!r} has invalid index {c.index!r}")
        if not c.name:
            raise OntologyError("class name must be non-empty")
        if c.kind not in ("emitter", "background"):
            raise OntologyError(f"class {c.name!r} has invalid kind {c.kind!r}")
        if not c.semantics or not c.provenance:
            raise OntologyError(f"class {c.name!r} is missing semantics or provenance")
    if sum(1 for c in ontology if c.kind == "background") == 0:
        raise OntologyError("ontology declares no background class; a detector without a "
                            "background class cannot distinguish absence of signal from a detection")


validate_ontology()


def labels(ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> List[str]:
    """Ordered label list, index-aligned with checkpoint output logits."""
    return [c.name for c in sorted(ontology, key=lambda c: c.index)]


def spec_by_index(index: int, ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> ClassSpec:
    for c in ontology:
        if c.index == index:
            return c
    raise OntologyError(f"index {index} is not defined in ontology {ONTOLOGY_ID}")


def spec_by_name(name: str, ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> ClassSpec:
    for c in ontology:
        if c.name == name:
            return c
    raise OntologyError(f"name {name!r} is not defined in ontology {ONTOLOGY_ID}")


def noise_indices(ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> List[int]:
    return [c.index for c in ontology if c.kind == "background"]


def emitter_indices(ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> List[int]:
    return [c.index for c in ontology if c.kind == "emitter"]


def is_background(index: int, ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> bool:
    try:
        return spec_by_index(index, ontology).kind == "background"
    except OntologyError:
        return False


def read_class_stats(path: str) -> Mapping[int, str]:
    """Read the dataset's own class_int -> class mapping. Ground truth for the ontology."""
    import csv
    out: Dict[int, str] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            key = next((k for k in ("class_int", "class id", "label_id") if k in row), None)
            name = next((k for k in ("class", "class_name", "name") if k in row), None)
            if key is None or name is None:
                raise OntologyError(f"{path}: expected class_int/class columns, got {list(row)}")
            out[int(row[key])] = row[name].strip()
    if not out:
        raise OntologyError(f"{path}: no rows")
    return out


def verify_against_dataset(path: str, ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> Mapping[int, str]:
    truth = read_class_stats(path)
    declared = {c.index: c.name for c in ontology}
    mismatched = {i: (truth[i], declared.get(i)) for i in truth if declared.get(i) != truth[i]}
    if mismatched:
        detail = ", ".join(f"index {i}: dataset={v[0]!r} ontology={v[1]!r}" for i, v in sorted(mismatched.items()))
        raise OntologyError(f"ontology contradicts dataset ground truth: {detail}")
    return truth


# ---------------------------------------------------------------- checkpoint binding
def classifier_head(state_dict: Mapping) -> Tuple[str, int]:
    """Return (key, out_features) for the classifier head of a state_dict."""
    two_d = [(k, v) for k, v in state_dict.items() if getattr(v, "ndim", 0) == 2]
    if not two_d:
        raise IncompatibleModelError("no 2-D tensor in state_dict: cannot locate a classifier head")
    named = [(k, v) for k, v in two_d
             if k.startswith(("fc.", "classifier.", "head."))]
    pool = named or two_d
    # The classifier is the last linear layer in execution order.
    key, value = pool[-1]
    return key, int(value.shape[0])


def bind_checkpoint(
    state_dict: Mapping,
    ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY,
    checkpoint_sha256: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    declared: Optional[Mapping] = None,
) -> Dict:
    """Bind a checkpoint to the ontology, or refuse it.

    Refuses when the head width does not match the ontology size, and when the
    checkpoint declares labels that contradict the ontology. Silent label guessing
    is what produced the Taranis-everywhere defect, so nothing here guesses.
    """
    head_key, num_classes = classifier_head(state_dict)
    expected = len(ontology)
    if num_classes != expected:
        raise IncompatibleModelError(
            f"checkpoint {checkpoint_path or '(unnamed)'} has a {num_classes}-output head "
            f"({head_key}) but ontology {ONTOLOGY_ID} v{ONTOLOGY_VERSION} defines {expected} "
            f"classes. Refusing to guess a label list; load a checkpoint trained with this "
            f"ontology or add a matching ontology."
        )
    if declared:
        declared_labels = declared.get("class_names") or declared.get("labels")
        if declared_labels is not None and list(declared_labels) != labels(ontology):
            raise IncompatibleModelError(
                f"checkpoint declares labels {list(declared_labels)} which do not match "
                f"ontology {ONTOLOGY_ID} {labels(ontology)}"
            )
    return {
        "ontology_id": ONTOLOGY_ID,
        "ontology_version": ONTOLOGY_VERSION,
        "head_key": head_key,
        "num_classes": num_classes,
        "labels": labels(ontology),
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "noise_indices": noise_indices(ontology),
        "emitter_indices": emitter_indices(ontology),
    }


def report_label(index: int, ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY) -> str:
    """Display name for a predicted index. Background never renders as an emitter."""
    try:
        c = spec_by_index(index, ontology)
    except OntologyError:
        return UNKNOWN_CLASS_NAME
    if c.kind == "background":
        return c.name
    return c.name


def check_report_consistency(
    index: int,
    reported: str,
    ontology: Sequence[ClassSpec] = CLASS_ONTOLOGY,
) -> Optional[str]:
    """Return an error string when a reported label violates the ontology."""
    try:
        c = spec_by_index(index, ontology)
    except OntologyError:
        return f"reported index {index} is not defined in {ONTOLOGY_ID}"
    if reported != c.name:
        return f"index {index} must be reported as {c.name!r}, got {reported!r}"
    return None
