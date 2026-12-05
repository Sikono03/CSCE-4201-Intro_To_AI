"""Automatic expert routing, continuous windowing, and an ordered ASL draft."""

from collections import deque
from dataclasses import dataclass
import json
from string import ascii_uppercase

import numpy as np

from demo_models import ROOT, resolve_preset, sha256
from landmarks import FEATURES, resample
from nlp_interface import render_signs
from predict import Prediction, Predictor


ROUTER = ROOT / "data/research/unified_router.json"
JOINT = ROOT / "data/research/unified_joint"
STATIC_LETTERS = frozenset(ascii_uppercase) - {"J", "Z"}


def letter(token):
    return len(token) == 1 and token in ascii_uppercase


def movement(window):
    """Measure wrist travel and handshape change in shoulder-scale geometry."""
    hands = window.reshape(-1, 75, 3)[:, 33:].reshape(-1, 2, 21, 3)
    visible = np.any(hands != 0, axis=(2, 3))
    travel = shape = 0.0
    for hand, seen in zip(hands.transpose(1, 0, 2, 3), visible.T):
        present = hand[seen, :, :2]
        if len(present) < 3:
            continue
        wrist = present[:, :1]
        width = np.linalg.norm(present[:, 9] - present[:, 0], axis=1)
        relative = (present - wrist) / np.maximum(width[:, None, None], 0.04)
        wrist_delta = np.linalg.norm(wrist[:, 0] - np.median(wrist[:, 0], axis=0), axis=1)
        shape_delta = np.linalg.norm(relative - np.median(relative, axis=0), axis=2).mean(axis=1)
        travel = max(travel, float(np.quantile(wrist_delta, 0.85)))
        shape = max(shape, float(np.quantile(shape_delta, 0.85)))
    return np.array([travel, shape, np.mean(visible.sum(axis=1) == 2), np.mean(visible.any(axis=1)),
                     np.mean(visible[:, 0])], dtype=np.float32)


def evidence(probabilities, geometry):
    ranked = np.sort(probabilities, axis=1)
    return np.column_stack((ranked[:, -1], ranked[:, -1] - ranked[:, -2], geometry))


@dataclass
class Expert:
    name: str
    predictor: Predictor
    digest: str

    def scores(self, windows):
        return self.predictor.probabilities(windows)


def load_experts(architecture):
    if architecture == "joint":
        model = JOINT / "joint.keras"
        labels = model.with_suffix(".labels.json")
        selection = json.loads((JOINT / "selection.json").read_text())
        if sha256(model) != selection["model_sha256"] or sha256(labels) != selection["labels_sha256"]:
            raise ValueError("Joint checkpoint or labels differ from the selected run")
        return [Expert("joint", Predictor.load(model, labels), sha256(model))]
    experts = []
    for name in ("original", "vocabulary", "improved"):
        preset = resolve_preset(name)
        experts.append(Expert(name, Predictor.load(preset.checkpoint, preset.labels), sha256(preset.checkpoint)))
    return experts


class RoutedRecognition:
    def __init__(self, experts, calibration, cutoff, margin=0.12):
        self.experts, self.calibration, self.cutoff, self.margin = experts, calibration, cutoff, margin
        self.labels = sorted({str(token) for expert in experts for token in expert.predictor.labels
                              if expert.name != "original" or letter(token)})

    def predict_many(self, windows):
        windows = np.asarray(windows, dtype=np.float32)
        if not len(windows):
            return []
        geometry = np.stack([movement(window) for window in windows])
        proposals = [{} for _ in windows]
        visible = geometry[:, 3] >= 0.5
        static = (geometry[:, 0] <= 0.40) & (geometry[:, 1] <= 0.42) & (geometry[:, 2] <= 0.20)
        for expert in self.experts:
            indices = np.flatnonzero(visible & static if expert.name == "original" else visible)
            if not len(indices):
                continue
            scores = expert.scores(windows[indices])
            features = evidence(scores, geometry[indices])
            coefficients = self.calibration[expert.name]
            logits = np.clip(features @ coefficients["weights"] + coefficients["bias"], -40, 40)
            confidence = 1 / (1 + np.exp(-logits))
            for i, values, score in zip(indices, scores, confidence):
                token = expert.predictor.labels[int(values.argmax())]
                if expert.name == "original" and not letter(token):
                    continue
                if token in STATIC_LETTERS and not static[i]:
                    continue
                proposals[i][token] = max(float(score), proposals[i].get(token, 0.0))
        decisions = []
        for options in proposals:
            ranked = sorted(options.items(), key=lambda item: item[1], reverse=True)
            if not ranked:
                decisions.append(Prediction(None, "", 0.0))
                continue
            token, score = ranked[0]
            separated = len(ranked) == 1 or score - ranked[1][1] >= self.margin
            decisions.append(Prediction(token if score >= self.cutoff and separated else None, token, score))
        return decisions

    def predict(self, window):
        return self.predict_many([window])[0]


def open_recognizer():
    try:
        profile = json.loads(ROUTER.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError("Automatic recognition settings are missing. See docs/unified_recognition.md.") from error
    architecture = profile["selected"]
    if architecture not in ("hybrid", "joint"):
        raise ValueError("Unsupported automatic recognition architecture")
    variant = profile["architectures"][architecture]
    experts = load_experts(architecture)
    if {e.name: e.digest for e in experts} != variant["checkpoints"]:
        raise ValueError("The automatic routing settings were fitted to different checkpoints")
    return RoutedRecognition(experts, variant["calibration"], variant["settings"]["cutoff"]), variant["settings"]


class SignStream:
    """Track stable tokens across overlapping windows with neutral re-arming."""

    def __init__(self, recognizer, *, window=22, step=4, agreement=2, release=5, transitions=True):
        self.recognizer = recognizer
        self.window, self.step, self.agreement, self.release, self.transitions = window, step, agreement, release, transitions
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=max(self.window * 2, 30))
        self.missing = self.clock = self.consecutive = 0
        self.current = Prediction(None, "", 0.0)
        self.pending = self.last = None
        self.ready = False

    @property
    def status(self):
        if self.ready:
            return "Ready to confirm"
        if not self.frames:
            return "Ready for a sign"
        return "Signing" if self.current.sign else "Looking for a clear sign"

    def _accept(self, candidate):
        self.last = candidate
        self.pending = None
        self.consecutive = 0
        self.ready = False
        return candidate

    def confirm(self):
        if self.ready and self.pending and self.pending != self.last:
            return self._accept(self.pending)
        return None

    def finish(self, manual=False):
        token = None
        if len(self.frames) >= 6 and (not self.last or self.transitions):
            # Use the latest hand-visible span. Bridge brief tracker dropouts within it.
            frames = list(self.frames)
            if self.missing:
                frames = frames[:-self.missing]
            if len(frames) >= 6:
                closed = self.recognizer.predict(resample(frames[-self.window:]))
                if closed.sign and closed.sign != self.last and (closed.sign == self.pending or not self.last):
                    token = closed.sign
                    self.current = closed
        if manual and self.ready and self.pending and self.pending != self.last:
            token = self.pending
        final = self.current
        self.reset()
        if manual and token:
            self.current = final
            self.pending, self.ready = token, True
            return None
        return token

    def update(self, vector, manual=False):
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (FEATURES,) or not np.isfinite(vector).all():
            raise ValueError("Expected one finite MediaPipe landmark vector")
        if not np.any(vector[99:]):
            if self.frames:
                self.frames.append(vector)
                self.missing += 1
                if self.missing >= self.release:
                    return self.finish(manual)
            return None
        if not self.frames:
            self.reset()
        self.frames.append(vector)
        self.missing = 0
        self.clock += 1
        if len(self.frames) < 8 or (self.clock - 8) % self.step:
            return None
        window = resample(list(self.frames)[-self.window:])
        self.current = self.recognizer.predict(window)
        token = self.current.sign
        if token == self.pending and token:
            self.consecutive += 1
        else:
            self.pending, self.consecutive = token, int(token is not None)
        self.ready = bool(token and token != self.last and self.consecutive >= self.agreement)
        if manual or not self.ready:
            return None
        if self.last is None or self.transitions and self.consecutive >= self.agreement + 1:
            return self._accept(token)
        return None


class SignDraft:
    """Group spelled letters while keeping the original ordered tokens for NLP."""

    def __init__(self):
        self.tokens = []
        self.english = None

    @property
    def raw(self):
        return " ".join(self.tokens).replace(" | ", " / ").rstrip(" |")

    @property
    def words(self):
        words, spelling = [], ""
        for token in [*self.tokens, "|"]:
            if letter(token):
                spelling += token
            else:
                if spelling:
                    words.append(spelling)
                    spelling = ""
                if token != "|":
                    words.append(token)
        return words

    def append(self, token):
        if token and (token != "|" or self.tokens and self.tokens[-1] != "|"):
            self.tokens.append(token)
            self.english = None

    def undo(self):
        if self.tokens:
            self.tokens.pop()
            self.english = None

    def clear(self):
        self.tokens.clear()
        self.english = None

    def finalize(self, refiner):
        # Alphabet I is never interpreted as the lexical first-person sign (ME).
        self.english = None
        words = self.words
        if words and len(words) == 1 and all(letter(t) or t == "|" for t in self.tokens):
            self.english = words[0]
        elif refiner and words and "I" not in words:
            self.english = render_signs(words, refiner).refined_english
        return self.english
