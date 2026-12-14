"""Keep frame capture, MediaPipe, and inference off the Qt GUI thread."""

from dataclasses import dataclass
import json
from queue import Empty, SimpleQueue
from threading import Event, Lock

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from landmarks import make_holistic, mp_drawing, mp_holistic, process_frame
from paused_data import camera_input
from paused_recognition import ADAPT, PROFILE, PausedRecognition, PausedStream, load_adaptation, open_paused
from precision_recognition import DIRECTORY as PRECISION, load_precision
from predict import Predictor
from unified_recognition import ROOT, ROUTER, SignStream, open_recognizer


BUNDLED_SETTINGS = {"window": 30, "step": 5, "agreement": 3, "release": 8, "transitions": False}


@dataclass(frozen=True)
class Preview:
    image: QImage
    status: str
    candidate: str
    confidence: float
    ready: bool


def downscale(frame, width):
    height, actual = frame.shape[:2]
    if actual <= width:
        return frame
    return cv2.resize(frame, (width, max(1, round(height * width / actual))), interpolation=cv2.INTER_AREA)


def image_for(frame, landmarks, mirror):
    preview = downscale(frame, 1280)
    if landmarks is not None:
        preview = preview.copy()
        for points, connections in (
            (landmarks.pose_landmarks, mp_holistic.POSE_CONNECTIONS),
            (landmarks.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS),
            (landmarks.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS),
        ):
            if points:
                mp_drawing.draw_landmarks(preview, points, connections)
    if mirror:
        preview = cv2.flip(preview, 1)
    rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()


def open_desktop_recognizer():
    if (PRECISION / "profile.json").is_file():
        return load_precision()
    adapted = ADAPT / "profile.json"
    if adapted.exists() and json.loads(adapted.read_text(encoding="utf-8"))["deploy"]:
        return load_adaptation()
    if PROFILE.exists():
        return open_paused()
    if ROUTER.exists():
        return open_recognizer()
    # A fresh clone includes the original 14-label checkpoint but intentionally
    # excludes the larger research checkpoints. Keep the desktop usable in that
    # reproducible configuration instead of failing on a missing router profile.
    return Predictor.load(ROOT / "model.keras", ROOT / "data/labels.json"), dict(BUNDLED_SETTINGS)


class CaptureThread(QThread):
    opened = Signal(str)
    failure = Signal(str)
    token = Signal(int, str)
    labels = Signal(object)

    def __init__(self, source, generation, manual, landmarks, *, loader=open_desktop_recognizer, parent=None):
        super().__init__(parent)
        self.source = source
        self.generation = generation
        self.manual = manual
        self.landmarks = landmarks
        self.loader = loader
        self.commands = SimpleQueue()
        self.stopping = Event()
        self._preview = None
        self._preview_lock = Lock()

    def latest(self):
        with self._preview_lock:
            value, self._preview = self._preview, None
            return value

    def stop(self):
        self.stopping.set()

    def _accept(self, token):
        if token and not self.stopping.is_set():
            self.token.emit(self.generation, token)

    def _receive(self, stream):
        # UI setters enqueue small commands. The model and its mutable state stay here.
        while True:
            try:
                action, value = self.commands.get_nowait()
            except Empty:
                break
            if action == "manual":
                self.manual = value
            elif action == "landmarks":
                self.landmarks = value
            elif action == "reset":
                self.generation = value
                stream.reset()
            elif action == "confirm":
                self._accept(stream.confirm())

    def run(self):
        capture = None
        try:
            recognizer, settings = self.loader()
            self.labels.emit(recognizer.labels)
            if self.stopping.is_set():
                return
            if isinstance(recognizer, PausedRecognition):
                stream = PausedStream(recognizer, **settings)
            else:
                stream = SignStream(recognizer, **{key: value for key, value in settings.items() if key != "cutoff"})
            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                raise RuntimeError("Could not open the camera or recording.")
            mirror = isinstance(self.source, int)
            with make_holistic() as tracker:
                seen = 0
                while not self.stopping.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        if not seen or mirror:
                            raise RuntimeError("The capture source stopped delivering frames.")
                        self._receive(stream)
                        self._accept(stream.finish(self.manual))
                        break
                    if not seen:
                        height, width = frame.shape[:2]
                        self.opened.emit(f"{'Live camera' if mirror else 'Video replay'} · {width} × {height}")
                    seen += 1
                    self._receive(stream)
                    results, features = process_frame(camera_input(frame), tracker)
                    self._accept(stream.update(features, self.manual))
                    picture = image_for(frame, results if self.landmarks else None, mirror)
                    update = Preview(picture, stream.status, stream.current.candidate, stream.current.confidence, stream.ready)
                    with self._preview_lock:
                        self._preview = update
        except Exception as error:
            if not self.stopping.is_set():
                self.failure.emit(str(error))
        finally:
            if capture is not None:
                capture.release()
