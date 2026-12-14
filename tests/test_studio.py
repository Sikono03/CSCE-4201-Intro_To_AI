import os
from queue import SimpleQueue
import stat
import sys
from threading import Event

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QDir, QObject, Signal
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import app
import studio_worker
from studio_worker import Preview, image_for


@pytest.fixture(scope="module")
def application():
    with app.macos_platform_plugins():
        yield QApplication.instance() or QApplication([])


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Finder visibility flags")
def test_hidden_platform_plugin_is_discoverable_for_the_application_lifetime(tmp_path, monkeypatch):
    bundled = tmp_path / "platforms"
    bundled.mkdir()
    cocoa = bundled / "libqcocoa.dylib"
    cocoa.touch()
    os.chflags(cocoa, stat.UF_HIDDEN)

    class InstalledQt:
        LibraryPath = app.QLibraryInfo.LibraryPath

        @staticmethod
        def path(location):
            return str(tmp_path)

    monkeypatch.setattr(app, "QLibraryInfo", InstalledQt)
    original = set(QCoreApplication.libraryPaths())
    assert not QDir(str(bundled)).entryList(["*.dylib"], QDir.Filter.Files)
    with app.macos_platform_plugins():
        root, = set(QCoreApplication.libraryPaths()) - original
        platforms = os.path.join(root, "platforms")
        assert QDir(platforms).entryList(["*.dylib"], QDir.Filter.Files) == [cocoa.name]
        assert os.readlink(os.path.join(platforms, cocoa.name)) == str(cocoa)
        assert cocoa.stat().st_flags & stat.UF_HIDDEN
    assert set(QCoreApplication.libraryPaths()) == original
    assert not os.path.exists(root)


class Worker(QObject):
    opened = Signal(str)
    failure = Signal(str)
    token = Signal(int, str)
    labels = Signal(object)
    finished = Signal()

    def __init__(self, source, generation, manual, landmarks, loader, parent):
        super().__init__(parent)
        self.landmarks = landmarks
        self.commands = SimpleQueue()
        self.stopping = Event()
        self.preview = Preview(QImage(100, 40, QImage.Format.Format_RGB32), "Signing", "ME", 0.8, True)

    def start(self):
        self.opened.emit("Live camera")

    def latest(self):
        item, self.preview = self.preview, None
        return item

    def stop(self):
        self.stopping.set()
        self.finished.emit()


def test_studio_camera_controls_and_generation_filter(application, monkeypatch):
    monkeypatch.setattr(app, "CaptureThread", Worker)
    window = app.Studio()
    assert window.landmarks.isChecked()
    window.start.click()
    assert window.worker is not None and window.worker.landmarks
    assert window.camera_status.text() == "Live camera"
    window.landmarks.setChecked(False)
    window.manual.setChecked(True)
    assert window.worker.commands.get_nowait() == ("landmarks", False)
    assert window.worker.commands.get_nowait() == ("manual", True)
    window.poll_preview()
    assert window.confirm.isEnabled()
    assert window.confidence.text() == "80% confidence"
    window.confirm.click()
    assert window.worker.commands.get_nowait() == ("confirm", None)
    window.worker.token.emit(0, "ME")
    assert window.raw.toPlainText() == "ME"
    window.clear.click()
    window.worker.token.emit(0, "YOU")
    window.worker.token.emit(1, "WATER")
    assert window.raw.toPlainText() == "WATER"
    window.stop.click()
    assert window.worker is None and window.start.isEnabled()
    window.close()


def test_studio_refines_and_copies_without_changing_raw_tokens(application):
    window = app.Studio()
    for token in ("YOU", "HUNGRY"):
        window.accept(0, token)
    window.finalize.click()
    for _ in range(70):
        if window.refinement is None:
            break
        QTest.qWait(10)
    assert window.raw.toPlainText() == "YOU HUNGRY"
    assert window.english.toPlainText() == "You are hungry."
    window.copy.click()
    assert application.clipboard().text() == "You are hungry."
    window.undo.click()
    window.apply_english(0, "Old result")
    assert window.raw.toPlainText() == "YOU" and not window.english.toPlainText()
    window.close()


@pytest.mark.parametrize(("tokens", "english"), [
    (("ME", "WANT1", "WATER"), "I want water."),
    (("WATER", "ME", "WANT1"), "I want water."),
    (("I",), "I"),
])
def test_studio_finalizes_with_coltons_refiner(application, monkeypatch, tokens, english):
    monkeypatch.setenv("ASL_NLP_T5", "off")
    window = app.Studio(refiner="asl_nlp:refine")
    for token in tokens:
        window.accept(0, token)
    window.finalize.click()
    for _ in range(70):
        if window.refinement is None:
            break
        QTest.qWait(10)
    assert window.raw.toPlainText() == " ".join(tokens)
    assert window.english.toPlainText() == english
    window.close()


def test_qimage_keeps_owned_pixels_and_mirror_is_preview_only():
    array = np.zeros((2, 2, 3), dtype=np.uint8)
    array[0, 0] = [5, 20, 250]
    image = image_for(array, None, mirror=True)
    assert array[0, 0].tolist() == [5, 20, 250]
    array[:] = 0
    assert image.pixelColor(1, 0).getRgb() == (250, 20, 5, 255)


def test_desktop_falls_back_to_the_bundled_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_worker, "PRECISION", tmp_path / "precision")
    monkeypatch.setattr(studio_worker, "ADAPT", tmp_path / "adapt")
    monkeypatch.setattr(studio_worker, "PROFILE", tmp_path / "paused.json")
    monkeypatch.setattr(studio_worker, "ROUTER", tmp_path / "router.json")
    loaded = object()
    calls = []

    def load(checkpoint, labels):
        calls.append((checkpoint, labels))
        return loaded

    monkeypatch.setattr(studio_worker.Predictor, "load", staticmethod(load))
    recognizer, settings = studio_worker.open_desktop_recognizer()
    assert recognizer is loaded
    assert calls == [(studio_worker.ROOT / "model.keras", studio_worker.ROOT / "data/labels.json")]
    assert settings == studio_worker.BUNDLED_SETTINGS
    settings["window"] = 1
    assert studio_worker.BUNDLED_SETTINGS["window"] == 30
