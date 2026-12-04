"""Run the saved classifier on processed landmarks or a segmented video."""

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from dataset import load_labels
from landmarks import FEATURES, SEQ_LEN, extract_video, make_holistic


@dataclass(frozen=True)
class Prediction:
    sign: str | None
    candidate: str
    confidence: float


def classify(probabilities, labels, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1")
    probabilities = np.asarray(probabilities)
    if (probabilities.shape != (len(labels),) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-4)):
        raise ValueError("Expected a probability vector in label order")
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    candidate = labels[index]
    return Prediction(candidate if confidence >= threshold else None, candidate, confidence)


class Predictor:
    def __init__(self, model, labels):
        if tuple(model.input_shape[1:]) != (SEQ_LEN, FEATURES):
            raise ValueError("Model input does not match the shared landmark format")
        if tuple(model.output_shape[1:]) != (len(labels),):
            raise ValueError("Model output does not match the label list")
        self.model = model
        self.labels = tuple(labels)

    @classmethod
    def load(cls, path, labels_path):
        from tensorflow import keras

        labels = load_labels(labels_path)
        sidecar = Path(path).with_suffix(".labels.json")
        if sidecar.is_file() and load_labels(sidecar) != labels:
            raise ValueError("Configured label ordering differs from the saved model")
        return cls(keras.models.load_model(path, compile=False), labels)

    def probabilities(self, sequences):
        x = np.asarray(sequences, dtype=np.float32)
        if (x.ndim != 3 or x.shape[1:] != (SEQ_LEN, FEATURES) or len(x) == 0
                or not np.isfinite(x).all() or np.any(~np.any(x, axis=(1, 2)))):
            raise ValueError(f"Expected finite nonempty landmark sequences of shape (N, {SEQ_LEN}, {FEATURES})")
        predictions = self.model(x, training=False).numpy()
        if not np.isfinite(predictions).all():
            raise ValueError("Model returned nonfinite scores")
        return predictions

    def predict(self, sequence, threshold=0.65):
        return classify(self.probabilities(np.asarray(sequence)[None])[0], self.labels, threshold)


class LiveRecognition:
    """Buffer frames, accept stable signs, and rearm after a hands-down pause."""

    def __init__(self, predictor, threshold=0.65, smoothing=3, stride=5, release_frames=8):
        if min(smoothing, stride, release_frames) < 1 or not 0 <= threshold <= 1:
            raise ValueError("Invalid live recognition settings")
        self.predictor = predictor
        self.threshold = threshold
        self.stride = stride
        self.release_frames = release_frames
        self.frames = deque(maxlen=SEQ_LEN)
        self.recent = deque(maxlen=smoothing)
        self.signs = []
        self.reset()

    def reset(self):
        self.frames.clear()
        self.recent.clear()
        self.signs.clear()
        self.last_sign = None
        self.prediction = None
        self.missing = 0
        self.until_prediction = 0

    def update(self, vector, visible):
        frame = np.asarray(vector, dtype=np.float32)
        if frame.shape != (FEATURES,) or not np.isfinite(frame).all():
            raise ValueError(f"Expected a finite landmark frame with {FEATURES} features")
        self.frames.append(frame)
        if not visible:
            self.missing += 1
            self.prediction = None
            self.recent.clear()
            if self.missing >= self.release_frames:
                self.last_sign = None
                self.frames.clear()
                self.until_prediction = 0
            return None
        self.missing = 0
        if self.predictor is None or len(self.frames) < SEQ_LEN:
            return None
        if self.until_prediction:
            self.until_prediction -= 1
            return None
        self.until_prediction = self.stride - 1
        self.prediction = self.predictor.predict(np.stack(self.frames), self.threshold)
        self.recent.append(self.prediction.sign)
        sign = self.prediction.sign
        if (sign and sign != self.last_sign and len(self.recent) == self.recent.maxlen
                and all(candidate == sign for candidate in self.recent)):
            self.signs.append(sign)
            self.last_sign = sign
            return sign
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model.keras")
    parser.add_argument("--labels", default="data/labels.json")
    parser.add_argument("--threshold", type=float, default=0.65)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--landmarks")
    source.add_argument("--video")
    args = parser.parse_args()
    predictor = Predictor.load(args.model, args.labels)
    if args.video:
        with make_holistic() as tracker:
            x = extract_video(args.video, tracker)
        if x is None:
            parser.error("Video has no decodable frames")
    else:
        x = np.load(args.landmarks, allow_pickle=False)
    x = x[None] if x.ndim == 2 else x
    output = [asdict(classify(row, predictor.labels, args.threshold))
              for row in predictor.probabilities(x)]
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
