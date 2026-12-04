"""Pause-first inference with whole-sign class evidence."""

from collections import deque
from dataclasses import dataclass
import json

import numpy as np

from demo_models import ROOT, resolve_preset, sha256
from landmarks import FEATURES, resample
from predict import Prediction, Predictor
from unified_recognition import Expert, evidence, letter, movement


PROFILE = ROOT / "data/research/paused_profile.json"
CHALLENGER = ROOT / "data/research/paused_word_challenger"
ADAPT = ROOT / "data/research/paused_adaptation"
REJECT = "_OTHER"
EMPTY = Prediction(None, "", 0.0)


def available_hands(vector, rest=False):
    points = vector.reshape(75, 3)
    hands = points[33:].reshape(2, 21, 3)
    present = np.any(hands != 0, axis=(1, 2))
    if rest and present.any():
        hips = points[23:25]
        if np.all(np.any(hips, axis=1)) and hips[:, 1].mean() > 0.85:
            return bool(np.any(hands[present, 0, 1] < hips[:, 1].mean() - 0.10))
    return bool(present.any())


@dataclass(frozen=True)
class Span:
    frames: np.ndarray
    active_frames: int


class PauseBuffer:
    """Collect all visible motion and close the event after a neutral interval."""

    def __init__(self, *, release=6, minimum=8, context=4, rest=False, maximum=160):
        if not (release > 0 and minimum > 0 and 0 <= context < maximum and maximum >= minimum):
            raise ValueError("Invalid paused recognition buffer settings")
        self.release, self.minimum, self.context, self.rest, self.maximum = release, minimum, context, rest, maximum
        self.reset()

    def reset(self):
        self.pre_roll = deque(maxlen=self.context)
        self.frames = deque(maxlen=self.maximum)
        self.active_frames = 0
        self.missing = 0

    def close(self):
        if not self.frames:
            return None
        source = list(self.frames)
        count = self.active_frames
        trailing = self.missing
        self.reset()
        if trailing:
            self.pre_roll.extend(source[-trailing:])
            # Retain observed neutral context, while excluding artificial all-zero padding.
            tail = [frame for frame in source[-trailing:][:self.context] if np.any(frame)]
            source = source[:-trailing] + tail
        if count < self.minimum or not source:
            return None
        return Span(np.stack(source), count)

    def push(self, vector):
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (FEATURES,) or not np.isfinite(vector).all():
            raise ValueError("Expected one finite MediaPipe landmark vector")
        if available_hands(vector, self.rest):
            if not self.frames:
                self.frames.extend(frame for frame in self.pre_roll if np.any(frame))
            self.frames.append(vector)
            self.missing = 0
            self.active_frames += 1
            return None
        if not self.frames:
            self.pre_roll.append(vector)
            return None
        self.frames.append(vector)
        self.missing += 1
        return self.close() if self.missing >= self.release else None


def normalize_pose_z(frames):
    """A depth-ablation view for domain diagnostics, preserving missing groups."""
    view = frames.copy()
    view[:, 2::3] = 0
    return view


def windows(frames, mode):
    """Select whole-sign or ablation windows in the frozen model layout."""
    if mode == "tail26":
        return np.stack([resample(frames[-26:])])
    whole = resample(frames)
    if mode == "whole":
        return np.stack([whole])
    if mode == "xy":
        return normalize_pose_z(np.stack([whole]))
    if mode != "dual":
        raise ValueError("Unknown paused window mode")
    visible = np.flatnonzero(np.any(frames[:, 99:], axis=1))
    tight = frames[visible[0]:visible[-1] + 1] if len(visible) else frames
    return np.stack([whole, resample(tight)])


def load_word_experts(architecture):
    if architecture == "specialists":
        items = []
        for name in ("vocabulary", "improved"):
            preset = resolve_preset(name)
            items.append(Expert(name, Predictor.load(preset.checkpoint, preset.labels), sha256(preset.checkpoint)))
        return items
    if architecture != "challenger":
        raise ValueError("Unknown paused recognition architecture")
    model = CHALLENGER / "joint.keras"
    labels = model.with_suffix(".labels.json")
    selection = json.loads((CHALLENGER / "selection.json").read_text())
    if sha256(model) != selection["model_sha256"] or sha256(labels) != selection["labels_sha256"]:
        raise ValueError("Paused challenger differs from the trained checkpoint")
    return [Expert("word_challenger", Predictor.load(model, labels), sha256(model))]


def measure(expert, clips, mode):
    """Pair each proposed label with calibration features for a complete sign."""
    geometry = np.stack([movement(resample(clip)) for clip in clips])
    views = np.stack([windows(clip, mode) for clip in clips])
    flat = views.reshape(-1, *views.shape[2:])
    responses = np.concatenate([expert.scores(flat[i:i + 96]) for i in range(0, len(flat), 96)])
    grouped = responses.reshape(len(clips), views.shape[1], -1)
    scores = grouped.mean(axis=1)
    consistent = (grouped.argmax(axis=2) == grouped.argmax(axis=2)[:, :1]).all(axis=1)
    features = np.column_stack((evidence(scores, geometry), consistent))
    labels = np.asarray(expert.predictor.labels)[scores.argmax(axis=1)]
    return labels, features


def reliability(features, calibration):
    logits = np.clip(features @ calibration["weights"] + calibration["bias"], -40, 40)
    return 1 / (1 + np.exp(-logits))


def word_decision(proposals, cutoff, gap):
    ranked = sorted(proposals, key=lambda item: item[1], reverse=True)
    if not ranked:
        return EMPTY
    token, probability = ranked[0]
    separated = len(ranked) == 1 or probability - ranked[1][1] >= gap
    return Prediction(token if probability >= cutoff and separated else None, token, float(probability))


class PausedRecognition:
    """Use calibrated word models first and the legacy letter model only as a fallback."""

    def __init__(self, words, letters, profile):
        self.words, self.letters, self.profile = words, letters, profile
        self.labels = sorted({str(token) for expert in words for token in expert.predictor.labels}
                             | {str(token) for token in letters.predictor.labels if letter(str(token))})

    def predict(self, frames, *, letters=True):
        if not len(frames) or not np.any(frames[:, 99:]):
            return EMPTY
        settings = self.profile["routing"]
        proposals = []
        for expert in self.words:
            labels, features = measure(expert, [frames], settings["view"])
            score = reliability(features, self.profile["calibration"][expert.name])[0]
            proposals.append((str(labels[0]), score))
        choice = word_decision(proposals, settings["cutoff"], settings["gap"])
        if choice.sign or not letters or choice.confidence >= settings["cutoff"]:
            return choice
        whole = resample(frames)
        wrist, shape, both, visible, _ = movement(whole)
        if wrist <= 0.26 and shape <= 0.32 and both <= 0.10 and visible >= 0.65:
            prediction = self.letters.predictor.predict(whole, 0.90)
            if prediction.sign and letter(prediction.sign):
                return prediction
        return choice


class PausedStream:
    """Perform one decision at closure and optionally hold it for explicit confirmation."""

    def __init__(self, recognizer, **settings):
        self.recognizer = recognizer
        self.buffer = PauseBuffer(**settings)
        self.reset()

    def reset(self):
        self.buffer.reset()
        self.current = EMPTY
        self.pending = None
        self.status = "Ready for a sign"

    @property
    def ready(self):
        return self.pending is not None

    def confirm(self):
        token, self.pending = self.pending, None
        if token:
            self.status = f"Accepted {token}"
        return token

    def _decide(self, span, manual):
        if span is None:
            return None
        self.current = self.recognizer.predict(span.frames)
        if manual:
            if self.current.candidate and self.current.confidence >= 0.38:
                self.pending = self.current.candidate
                self.status = "Review candidate, then Confirm"
            else:
                self.status = "Uncertain sign"
            return None
        token = self.current.sign
        self.status = f"Accepted {token}" if token else "Uncertain sign"
        return token

    def update(self, vector, manual=False):
        was_active = bool(self.buffer.frames)
        span = self.buffer.push(vector)
        if self.buffer.frames and not was_active:
            self.current, self.pending = EMPTY, None
            self.status = "Collecting sign. Pause when finished"
        return self._decide(span, manual)

    def finish(self, manual=False):
        return self._decide(self.buffer.close(), manual)


class AdaptedRecognition(PausedRecognition):
    """Use the cross-source lexical head and retain the isolated course letter head."""

    def __init__(self, predictor, letters, depth, cutoff, letter_first=False):
        self.model = predictor
        self.letters = letters
        self.depth = depth
        self.cutoff = cutoff
        self.letter_first = letter_first
        self.labels = sorted((set(predictor.labels) - {REJECT}) | {t for t in letters.predictor.labels if letter(t)})

    def letter_candidate(self, frame):
        wrist, shape, both, visibility, _ = movement(frame)
        if wrist > .26 or shape > .32 or both > .10 or visibility < .65:
            return None
        decision = self.letters.predictor.predict(frame, .90)
        if decision.sign and letter(decision.sign):
            return decision
        return None

    def predict(self, frames):
        if not np.any(frames[:, 99:]):
            return EMPTY
        whole = resample(frames)
        if self.letter_first and (candidate := self.letter_candidate(whole)):
            return candidate
        model_input = normalize_pose_z(np.stack([whole]))[0] if self.depth == "xy" else whole
        result = self.model.predict(model_input, self.cutoff)
        if result.candidate == REJECT:
            return EMPTY
        if result.sign or self.letter_first:
            return result
        return self.letter_candidate(whole) or result


def load_adaptation(directory=ADAPT):
    profile = json.loads((directory / "profile.json").read_text())
    chosen = profile["chosen"]
    checkpoint = directory / f"{chosen['depth']}.keras"
    mapping = checkpoint.with_suffix(".labels.json")
    selected = profile["training"][chosen["depth"]]
    letters = load_letters()
    if (sha256(checkpoint) != selected["weights_sha256"] or sha256(mapping) != selected["labels_sha256"]
            or letters.digest != profile["legacy_letters_sha256"]):
        raise ValueError("Domain-adapted recognition artifacts do not match the frozen profile")
    recognition = AdaptedRecognition(Predictor.load(checkpoint, mapping), letters, chosen["depth"],
                                     chosen["cutoff"], chosen["letter_first"])
    return recognition, profile["segmentation"]


def open_paused():
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    selected = profile["architectures"][profile["selected"]]
    experts = load_word_experts(profile["selected"])
    letters = load_letters()
    loaded = {expert.name: expert.digest for expert in [*experts, letters]}
    if loaded != selected["checkpoints"]:
        raise ValueError("Paused recognition settings were fitted to different model files")
    return PausedRecognition(experts, letters, selected), selected["segmentation"]


def load_letters():
    model = ROOT / "model.keras"
    return Expert("original", Predictor.load(model, ROOT / "data/labels.json"), sha256(model))
