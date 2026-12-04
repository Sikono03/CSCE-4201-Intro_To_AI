"""Resolve the two local webcam profiles and check checkpoint provenance."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

from dataset import load_labels


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "data/research/citizen_run"
PRESETS = ("original", "improved")


@dataclass(frozen=True)
class DemoModel:
    title: str
    checkpoint: Path
    labels: Path


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def resolve_preset(preset, run_dir=None):
    if preset == "original":
        return DemoModel("Original LSTM (14 classes)", ROOT / "model.keras", ROOT / "data/labels.json")
    if preset != "improved":
        raise ValueError(f"Unknown webcam preset {preset!r}")

    run_dir = Path(run_dir) if run_dir is not None else DEFAULT_RUN
    selection_file = run_dir / "selection.json"
    if not selection_file.is_file():
        raise FileNotFoundError(f"Missing {selection_file}. Reproduce the local run using docs/demo_guide.md.")
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    winner = selection.get("winner") if isinstance(selection, dict) else None
    if not isinstance(winner, str) or not winner.isascii() or not winner.isidentifier():
        raise ValueError("The run selection has an invalid checkpoint name")
    checkpoint = run_dir / f"{winner}.keras"
    labels = ROOT / "research/labels_citizen.json"
    for path, key in ((checkpoint, "model_sha256"), (labels, "labels_sha256")):
        if sha256(path) != selection.get(key):
            raise ValueError(f"{path.name} does not match the run selection's SHA-256")
    sidecar = checkpoint.with_suffix(".labels.json")
    if load_labels(sidecar) != load_labels(labels):
        raise ValueError("The checkpoint label order differs from the five-class preset")
    architecture = "BiLSTM" if winner.startswith("hand_bilstm") else "LSTM"
    return DemoModel(f"ASL Citizen {architecture} (5 classes)", checkpoint, labels)
