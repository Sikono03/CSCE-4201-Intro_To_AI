"""Segment paused signs and edit the accepted transcript."""

from collections import deque
from enum import Enum
from string import ascii_uppercase

import numpy as np

from landmarks import FEATURES, resample
from nlp_interface import render_signs


class Phase(str, Enum):
    IDLE = "Ready"
    SIGNING = "Collecting sign"
    CANDIDATE = "Candidate"
    WAITING = "Lower hands to continue"
    UNCERTAIN = "Uncertain, try again"


class SegmentRecognizer:
    """Accept at most one token per hand-visible segment after a neutral pause."""

    def __init__(self, predictor, labels, *, threshold=0.65, stride=5, agreement=2,
                 min_frames=12, release_frames=6, max_frames=150, manual=False):
        if (min(min_frames, release_frames, stride, agreement) < 1
                or max_frames < min_frames or not 0 <= threshold <= 1):
            raise ValueError("Invalid segmentation settings")
        self.predictor = predictor
        self.labels = frozenset(labels)
        self.threshold, self.stride = threshold, stride
        self.min_frames, self.release_frames, self.max_frames = min_frames, release_frames, max_frames
        self.manual = manual
        self.evidence = deque(maxlen=agreement)
        self.reset()

    def reset(self):
        self.frames = []
        self.missing = 0
        self.phase = Phase.IDLE
        self.prediction = None
        self.evidence.clear()

    def score(self, frames):
        self.prediction = self.predictor.predict(resample(frames), self.threshold)
        label = self.prediction.sign
        return label if label in self.labels else None

    def stable(self, label):
        return label and len(self.evidence) == self.evidence.maxlen and all(x == label for x in self.evidence)

    def finish(self):
        if not self.frames:
            if self.phase == Phase.WAITING:
                self.reset()
            return None
        visible_span = self.frames[:len(self.frames) - self.missing]
        label = self.score(visible_span) if len(visible_span) >= self.min_frames else None
        accepted = self.stable(label)
        self.frames.clear()
        self.missing = 0
        self.evidence.clear()
        if accepted and self.manual:
            self.evidence.extend([label] * self.evidence.maxlen)
            self.phase = Phase.CANDIDATE
        else:
            self.phase = Phase.IDLE if accepted else Phase.UNCERTAIN
        return label if accepted and not self.manual else None

    def confirm(self):
        label = self.prediction.sign if self.prediction else None
        if self.phase != Phase.CANDIDATE or not self.stable(label):
            return None
        was_visible = bool(self.frames)
        self.reset()
        if was_visible:
            self.phase = Phase.WAITING
        return label

    def update(self, frame, visible):
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (FEATURES,) or not np.isfinite(frame).all():
            raise ValueError(f"Expected a finite landmark frame with {FEATURES} features")
        if not visible:
            if self.frames:
                self.frames.append(frame)
            if self.frames or self.phase == Phase.WAITING:
                self.missing += 1
                if self.missing == self.release_frames:
                    return self.finish()
            return None
        self.missing = 0
        if self.phase == Phase.WAITING:
            return None
        if not self.frames:
            self.reset()
            self.phase = Phase.SIGNING
        if len(self.frames) == self.max_frames:
            self.frames.clear()
            self.evidence.clear()
            self.prediction = None
            self.phase = Phase.WAITING
            return None
        self.frames.append(frame)
        if len(self.frames) >= self.min_frames and (len(self.frames) - self.min_frames) % self.stride == 0:
            label = self.score(self.frames)
            self.evidence.append(label)
            self.phase = Phase.CANDIDATE if self.stable(label) else Phase.SIGNING
        return None


class Transcript:
    """Keep letters and lexical glosses distinct through editing and refinement."""

    def __init__(self, mode):
        self.mode = mode
        self.tokens = []
        self.output = None

    @property
    def raw(self):
        return "".join(self.tokens) if self.mode == "alphabet" else " ".join(self.tokens)

    def add(self, token):
        if token is not None:
            self.tokens.append(token)
            self.output = None
        return token

    def space(self):
        if self.mode == "alphabet" and self.tokens and self.tokens[-1] != " ":
            self.add(" ")

    def remove(self):
        if self.tokens:
            self.tokens.pop()
            self.output = None

    def clear(self):
        self.tokens.clear()
        self.output = None

    def finalize(self, refiner=None):
        self.output = None
        if self.mode == "alphabet":
            value = self.raw.strip()
            self.output = value or None
        else:
            rendered = render_signs(self.tokens, refiner)
            self.output = rendered.refined_english
        return self.output


def mode_labels(labels, mode):
    return [label for label in labels if (len(label) == 1 and label in ascii_uppercase) == (mode == "alphabet")]
