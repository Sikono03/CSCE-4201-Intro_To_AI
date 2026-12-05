"""Resolve local webcam presets and check checkpoint provenance."""

from dataclasses import dataclass, field
from hashlib import file_digest
import json
from pathlib import Path

from dataset import load_labels


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "data/research/citizen_run"
VOCABULARY_RUN = ROOT / "data/research/vocabulary_run"
PRESETS = ("original", "improved", "alphabet", "vocabulary", "expanded")
MODE_PRESETS = {"alphabet": "alphabet", "vocabulary": "vocabulary", "sentence": "vocabulary"}


@dataclass(frozen=True)
class DemoModel:
    title: str
    checkpoint: Path
    labels: Path
    segment_settings: dict = field(default_factory=dict)


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def resolve_preset(preset, run_dir=None):
    if preset in {"original", "alphabet"}:
        title = "Original LSTM (14 classes)" if preset == "original" else "Original LSTM (letters A-I)"
        return DemoModel(title, ROOT / "model.keras", ROOT / "data/labels.json")
    if preset not in {"improved", "vocabulary", "expanded"}:
        raise ValueError(f"Unknown webcam preset {preset!r}")

    expanded = preset != "improved"
    run_dir = Path(run_dir) if run_dir is not None else VOCABULARY_RUN if expanded else DEFAULT_RUN
    selection_file = run_dir / "selection.json"
    if not selection_file.is_file():
        raise FileNotFoundError(f"Missing {selection_file}. Reproduce the local run using docs/demo_guide.md.")
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    winner = selection.get("winner") if isinstance(selection, dict) else None
    if not isinstance(winner, str) or not winner.isascii() or not winner.isidentifier():
        raise ValueError("The run selection has an invalid checkpoint name")
    checkpoint = run_dir / f"{winner}.keras"
    labels = ROOT / ("research/labels_vocabulary.json" if expanded else "research/labels_citizen.json")
    for path, key in ((checkpoint, "model_sha256"), (labels, "labels_sha256")):
        if sha256(path) != selection.get(key):
            raise ValueError(f"{path.name} does not match the run selection's SHA-256")
    sidecar = checkpoint.with_suffix(".labels.json")
    label_names = load_labels(labels)
    if load_labels(sidecar) != label_names:
        raise ValueError("The checkpoint label order differs from the preset")
    architecture = "BiLSTM" if winner.startswith("hand_bilstm") else "LSTM"
    title = f"ASL Citizen {architecture} ({len(label_names)} classes)"
    operating_point = run_dir / "operating_point.json"
    if expanded and operating_point.is_file():
        operating = json.loads(operating_point.read_text(encoding="utf-8"))
        if operating.get("model_sha256") != selection["model_sha256"]:
            raise ValueError("The operating point does not match the selected checkpoint")
        selected = operating.get("winner")
        settings = selected.get("settings") if isinstance(selected, dict) else None
        if not isinstance(settings, dict) or set(settings) - {"threshold", "agreement", "min_frames", "stride"}:
            raise ValueError("The expanded operating point contains invalid settings")
        return DemoModel(title, checkpoint, labels, settings)
    return DemoModel(title, checkpoint, labels)
