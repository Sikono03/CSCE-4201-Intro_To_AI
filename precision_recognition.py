"""Hand geometry and motion experts for the unified paused recognizer."""

import json

import numpy as np

from demo_models import ROOT, sha256
from landmarks import resample
from paused_recognition import ADAPT, EMPTY, REJECT, PausedRecognition, load_adaptation, normalize_pose_z
from predict import Prediction
from unified_recognition import movement


DIRECTORY = ROOT / "data/research/precision"
FOCUS = frozenset(("SORRY", "ME", "HUNGRY", "THIRSTY"))
TIPS = np.array([4, 8, 12, 16, 20])
MCP = np.array([2, 5, 9, 13, 17])
FINGER_BASE = np.array([1, 5, 9, 13, 17])
PAIR = np.triu_indices(5, 1)


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-6)


def hand_geometry(hands, depth=True):
    """Describe finger articulation in a wrist-centred reference and preserve palm orientation."""
    hands = np.array(hands, dtype=np.float32, copy=True)
    if not depth:
        hands[..., 2] = 0.
    points = hands - hands[..., :1, :]
    scale = np.linalg.norm(points[..., 9, :], axis=-1, keepdims=True)
    points /= np.maximum(scale[..., None], 1e-4)
    forward = unit(points[..., 9, :])
    across = points[..., 5, :] - points[..., 17, :]
    across = unit(across - (across * forward).sum(axis=-1, keepdims=True) * forward)
    side = np.cross(forward, across)
    local = np.stack([(points * axis[..., None, :]).sum(axis=-1) for axis in (across, forward, side)], axis=-1)
    local[..., 2] = np.abs(local[..., 2])
    starts, mids, ends = FINGER_BASE, FINGER_BASE + 1, FINGER_BASE + 2
    a = unit(points[..., mids, :] - points[..., starts, :])
    b = unit(points[..., ends, :] - points[..., mids, :])
    c = unit(points[..., TIPS, :] - points[..., ends, :])
    tip_distances = np.linalg.norm(points[..., TIPS[PAIR[0]], :] - points[..., TIPS[PAIR[1]], :], axis=-1)
    tip_to_palm = np.linalg.norm(points[..., TIPS, :] - points[..., MCP, :], axis=-1)
    screen = np.column_stack((np.abs(forward[..., 0]), forward[..., 1], np.abs(forward[..., 2]),
                             np.abs(across[..., 1]), np.abs(across[..., 2])))
    fingers = unit(points[..., TIPS, :] - points[..., MCP, :])[..., 1]
    return np.concatenate((local[..., 1:, :].reshape(len(points), -1), (a * b).sum(axis=-1),
                           (b * c).sum(axis=-1), tip_distances, tip_to_palm, screen, fingers), axis=-1)


def dominant(frames):
    points = frames.reshape(-1, 75, 3)
    hands = points[:, 33:].reshape(-1, 2, 21, 3)
    visibility = np.any(hands, axis=(2, 3))
    side = int(visibility.sum(axis=0).argmax())
    seen = visibility[:, side]
    return hands[seen, side], points[seen, :33]


def motion_geometry(frames, depth=True):
    hands, pose = dominant(frames)
    if len(hands) < 5:
        return None
    hand_shape = hand_geometry(hands, depth)
    wrist = hands[:, 0, :2].copy()
    fingertip = hands[:, 8, :2].copy()
    nose = pose[:, 0, :2].copy()
    # Mirroring changes x direction, but the signed orientation towards the body is useful.
    mirror = 1 if np.median(wrist[:, 0]) >= 0 else -1
    for values in (wrist, fingertip, nose):
        values[:, 0] *= mirror
    wrist, fingertip, nose = (resample(items) for items in (wrist, fingertip, nose))
    wrist, fingertip, nose = (np.stack([np.median(part, axis=0) for part in np.array_split(items, 5)])
                              for items in (wrist, fingertip, nose))
    travel = np.diff(wrist, axis=0)
    tip_travel = np.diff(fingertip, axis=0)
    finger_to_nose = np.linalg.norm(fingertip - nose, axis=-1)
    shape = np.median(hand_shape, axis=0)
    return np.concatenate((shape, wrist.ravel(), fingertip.ravel(), travel.ravel(), tip_travel.ravel(),
                           finger_to_nose, np.ptp(wrist, axis=0), np.ptp(fingertip, axis=0), movement(frames)[:4]))


class LinearScores:
    """Portable multinomial classifier containing only numeric fit parameters."""

    def __init__(self, settings):
        self.labels = tuple(settings["labels"])
        self.center = np.asarray(settings["center"], dtype=np.float32)
        self.scale = np.asarray(settings["scale"], dtype=np.float32)
        self.weights = np.asarray(settings["weights"], dtype=np.float32)
        self.bias = np.asarray(settings["bias"], dtype=np.float32)
        self.depth = settings["depth"]
        size = len(self.center)
        if (len(self.labels) < 2 or len(set(self.labels)) != len(self.labels) or self.center.shape != (size,)
                or self.scale.shape != (size,) or self.weights.shape != (len(self.labels), size)
                or self.bias.shape != (len(self.labels),) or np.any(self.scale <= 0)
                or any(not np.isfinite(v).all() for v in (self.center, self.scale, self.weights, self.bias))):
            raise ValueError("Invalid geometry classifier dimensions or parameters")

    def probabilities(self, features):
        logits = (features - self.center) / self.scale @ self.weights.T + self.bias
        scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return scores / scores.sum(axis=-1, keepdims=True)


def proposal(scores, labels):
    ranked = np.argsort(scores)
    index = ranked[-1]
    return str(labels[index]), float(scores[index]), float(scores[index] - scores[ranked[-2]])


def letter_evidence(model, frames):
    points = frames.reshape(-1, 75, 3)
    tracks = points[:, 33:].reshape(-1, 2, 21, 3)
    seen = np.any(tracks, axis=(2, 3))
    candidates = np.flatnonzero(seen.mean(axis=0) >= .55)
    if not len(candidates):
        return None
    # A stationary hand by the hip is common in cropped signing video.
    height = {int(side): float(np.median(tracks[seen[:, side], side, 0, 1])) for side in candidates}
    primary = min(height, key=height.get)
    if len(height) == 2 and abs(height[0] - height[1]) < .36:
        return None
    present = seen[:, primary]
    hands, pose = tracks[present, primary], points[present, :33]
    if len(hands) < 8:
        return None
    outer = len(hands) // 7
    core = hands[outer:len(hands) - outer]
    y = float(np.median(core[:, 0, 1] - pose[outer:len(hands) - outer, 0, 1]))
    sample = resample(core, 12)
    # Average centre frames to discount brief handshapes on entry and exit.
    feature = hand_geometry(sample, model.depth)
    scores = model.probabilities(feature)
    name, confidence, gap = proposal(scores.mean(axis=0), model.labels)
    agreement = float(np.mean(scores.argmax(axis=1) == model.labels.index(name)))
    wrists = sample[:, 0, :2]
    travels = np.linalg.norm(wrists - np.median(wrists, axis=0), axis=1)
    relative = sample[:, :, :2] - sample[:, :1, :2]
    relative /= np.maximum(np.linalg.norm(relative[:, 9], axis=1)[:, None, None], .04)
    changes = np.linalg.norm(relative - np.median(relative, axis=0), axis=-1).mean(axis=1)
    travel, shape = np.quantile(travels, .85), np.quantile(changes, .85)
    return name, confidence, gap, agreement, float(travel), float(shape), y


def route(word, focused, letter, settings):
    if letter is not None:
        token, probability, gap, agreement, travel, shape, height = letter
        if (probability >= settings["letter_cutoff"] and gap >= settings["letter_gap"]
                and agreement >= .67 and travel <= settings["wrist_limit"] and shape <= settings["shape_limit"]
                and height <= settings["height_limit"] and word.confidence < settings["word_lock"]
                and (focused is None or focused[1] < settings["focus_lock"] or focused[0] == REJECT)):
            return Prediction(token, token, probability)
    if focused is not None:
        token, probability, gap = focused
        cutoff = settings["focus_cutoff"] if word.candidate in FOCUS else settings["focus_rescue"]
        if token in FOCUS and probability >= cutoff and gap >= .14:
            return Prediction(token, token, probability)
    return word


class PrecisionRecognition(PausedRecognition):
    """Fuse motion and hand-shape evidence while retaining the baseline lexical head."""

    def __init__(self, base, word_motion, alphabet, settings):
        self.base, self.word_motion, self.alphabet, self.settings = base, word_motion, alphabet, settings
        self.labels = sorted(set(base.labels) | set(alphabet.labels))

    def evidence(self, frames):
        if not len(frames) or not np.any(frames[:, 99:]):
            return EMPTY, None, None
        whole = resample(frames)
        model_input = normalize_pose_z(whole[None])[0] if self.base.depth == "xy" else whole
        word = self.base.model.predict(model_input, self.base.cutoff)
        if word.candidate == REJECT:
            word = EMPTY
        features = motion_geometry(frames, self.word_motion.depth)
        focus = (proposal(self.word_motion.probabilities(features), self.word_motion.labels)
                 if features is not None else None)
        return word, focus, letter_evidence(self.alphabet, frames)

    def predict(self, frames):
        return route(*self.evidence(frames), self.settings)


def load_precision(directory=DIRECTORY):
    profile = json.loads((directory / "profile.json").read_text())
    if profile["base_sha256"] != sha256(ADAPT / "profile.json"):
        raise ValueError("Precision routing was fitted to a different baseline")
    base, segmentation = load_adaptation()
    alphabet = LinearScores(profile["alphabet"])
    motion = LinearScores(profile["motion"])
    static_letters = set("ABCDEFGHIKLMNOPQRSTUVWXY")
    if set(motion.labels) != (FOCUS | {REJECT}) or not set(alphabet.labels) <= static_letters:
        raise ValueError("Precision label mapping is incompatible with desktop recognition")
    return PrecisionRecognition(base, motion, alphabet, profile["settings"]), segmentation
