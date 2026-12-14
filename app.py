"""Launch the ASL desktop application."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from PySide6.QtCore import QCoreApplication, QDir, QLibraryInfo, QProcess, QRect, QRectF, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPainterPath, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QMainWindow, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from dataset import load_labels
from nlp_interface import load_refiner
from sentence_rules import english_glosses, guarded, refine
from studio_worker import CaptureThread, open_desktop_recognizer
from unified_recognition import ROOT, SignDraft, letter


def button(text, callback, primary=False):
    control = QPushButton(text)
    control.clicked.connect(callback)
    if primary:
        control.setObjectName("primary")
    return control


def label(text, style=""):
    item = QLabel(text)
    item.setObjectName(style)
    item.setTextFormat(Qt.TextFormat.PlainText)
    return item


def output_box(name, placeholder, minimum):
    box = QPlainTextEdit()
    box.setObjectName(name)
    box.setReadOnly(True)
    box.setPlaceholderText(placeholder)
    box.setMinimumHeight(minimum)
    return box


class CameraView(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("cameraView")
        self.setMinimumSize(360, 240)
        self.setAccessibleName("Camera preview")
        self.image = QImage()
        self.message = label("Camera is off", "placeholder")
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)

    def show_image(self, image):
        self.image = image
        self.message.setVisible(image.isNull())
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.image.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        inner = self.rect().adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(QRectF(inner), 15, 15)
        painter.setClipPath(path)
        painter.fillRect(inner, QColor("#0b1016"))
        size = self.image.size().scaled(inner.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(inner.x() + (inner.width() - size.width()) // 2,
                       inner.y() + (inner.height() - size.height()) // 2,
                       size.width(), size.height())
        painter.drawImage(target, self.image)
        painter.end()


class RefinementThread(QThread):
    result = Signal(int, object)
    failure = Signal(int, str)

    def __init__(self, tokens, revision, specification, parent):
        super().__init__(parent)
        self.tokens, self.revision, self.specification = list(tokens), revision, specification

    def run(self):
        try:
            draft = SignDraft()
            draft.tokens = self.tokens
            refiner = guarded(english_glosses(load_refiner(self.specification))) if self.specification else refine
            self.result.emit(self.revision, draft.finalize(refiner))
        except Exception as error:
            self.failure.emit(self.revision, str(error))


class Studio(QMainWindow):
    def __init__(self, camera=0, refiner=None, loader=open_desktop_recognizer):
        super().__init__()
        self.camera_index, self.refiner, self.loader = camera, refiner, loader
        self.draft = SignDraft()
        self.worker = self.refinement = None
        self.generation = self.revision = 0
        self.closing = self.capture_failed = self.is_replay = False
        # Start with the labels guaranteed to exist in a fresh clone. The capture
        # worker replaces this list after it selects an advanced local profile.
        self.available_labels = load_labels(ROOT / "data/labels.json")
        self.speech = QProcess(self)
        self.speech.finished.connect(lambda *_: self.notice.setText("Speech finished."))
        self.setWindowTitle("ASL Recognition")
        self.resize(1120, 700)
        self.setMinimumSize(825, 595)
        self.setStyleSheet((ROOT / "studio_style.qss").read_text(encoding="utf-8"))
        self._build()
        self.create_shortcuts()
        self.watch = QTimer(self, interval=32)
        self.watch.timeout.connect(self.poll_preview)
        self.watch.start()
        self.sync_draft()

    def _build(self):
        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(22, 18, 22, 18)
        page.setSpacing(14)

        heading = QHBoxLayout()
        heading.addWidget(label("ASL Recognition", "title"))
        heading.addStretch()
        heading.addWidget(button("Supported signs", self.show_vocabulary))
        page.addLayout(heading)

        columns = QHBoxLayout()
        columns.setSpacing(14)
        camera = QVBoxLayout()
        camera.setSpacing(10)
        self.camera_status = label("Camera off", "status")
        camera.addWidget(self.camera_status)
        self.preview = CameraView()
        camera.addWidget(self.preview, 1)
        camera_controls = QHBoxLayout()
        self.start = button("Start camera", self.start_camera, True)
        self.stop = button("Stop", self.stop_camera)
        self.stop.setEnabled(False)
        self.open = button("Replay video", self.open_video)
        self.landmarks = QCheckBox("Landmarks")
        self.landmarks.setChecked(True)
        self.landmarks.toggled.connect(lambda checked: self.command("landmarks", checked))
        for control in (self.start, self.stop, self.open):
            camera_controls.addWidget(control)
        camera_controls.addStretch()
        camera_controls.addWidget(self.landmarks)
        camera.addLayout(camera_controls)
        camera.addWidget(label("Pause with hands out of view to separate repeated signs.", "muted"))
        columns.addLayout(camera, 7)

        panel = QFrame(objectName="panel")
        panel.setMinimumWidth(324)
        result = QVBoxLayout(panel)
        result.setContentsMargins(17, 15, 17, 15)
        result.setSpacing(7)
        current = QHBoxLayout()
        current.addWidget(label("Current sign", "section"))
        current.addStretch()
        self.confidence = label("No score", "score")
        current.addWidget(self.confidence)
        result.addLayout(current)
        self.candidate = label("—", "candidate")
        result.addWidget(self.candidate)
        self.progress = QProgressBar(textVisible=False)
        self.progress.setAccessibleName("Routing confidence")
        result.addWidget(self.progress)
        self.recognition_status = label("Start the camera to recognize a sign", "muted")
        self.recognition_status.setWordWrap(True)
        result.addWidget(self.recognition_status)

        self.raw = output_box("sequence", "Accepted letters and word signs", 52)
        self.words = output_box("words", "Spelling groups and words", 52)
        self.english = output_box("english", "Finalize to build an English sentence", 65)
        for title, output in (("Raw sequence", self.raw), ("Letters and words", self.words), ("English sentence", self.english)):
            result.addWidget(label(title, "section"))
            result.addWidget(output, 1)

        self.manual = QCheckBox("Manual confirmation")
        self.manual.toggled.connect(lambda checked: self.command("manual", checked))
        result.addWidget(self.manual)
        controls = QGridLayout()
        self.confirm = button("Confirm", lambda: self.command("confirm", None))
        self.confirm.setEnabled(False)
        self.undo = button("Undo", self.undo_token)
        self.clear = button("Clear", self.clear_draft)
        self.boundary = button("Space", lambda: self.accept(self.generation, "|"))
        self.finalize = button("Finalize", self.finish_sentence, True)
        self.copy = button("Copy", self.copy_text)
        self.speak = button("Speak", self.speak_text)
        for index, item in enumerate((self.confirm, self.undo, self.clear, self.boundary, self.finalize, self.copy, self.speak)):
            controls.addWidget(item, index // 4, index % 4)
        self.speak.setVisible(shutil.which("say") is not None)
        result.addLayout(controls)
        self.notice = label("", "muted")
        self.notice.setWordWrap(True)
        result.addWidget(self.notice)
        columns.addWidget(panel, 4)
        page.addLayout(columns, 1)

    def create_shortcuts(self):
        for key, handler in (("Return", self.finish_sentence), ("Backspace", self.undo_token),
                             ("Ctrl+Space", lambda: self.command("confirm", None))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(handler)

    def command(self, action, value):
        if self.worker is not None:
            self.worker.commands.put((action, value))

    def start_camera(self):
        self.start_source(self.camera_index)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Replay a recording", "", "Video (*.mp4 *.mov *.avi *.mkv)")
        if path:
            self.start_source(path)

    def start_source(self, source):
        if self.worker is not None:
            return
        self.capture_failed = False
        self.is_replay = isinstance(source, str)
        self.preview.message.setText("Opening recording…" if self.is_replay else "Opening camera…")
        self.preview.show_image(QImage())
        self.camera_status.setText("Loading recognition")
        self.recognition_status.setText("Starting")
        self.start.setEnabled(False)
        self.open.setEnabled(False)
        self.stop.setEnabled(True)
        worker = CaptureThread(source, self.generation, self.manual.isChecked(), self.landmarks.isChecked(),
                               loader=self.loader, parent=self)
        worker.opened.connect(self.camera_status.setText)
        worker.token.connect(self.accept)
        worker.failure.connect(self.on_capture_failure)
        worker.labels.connect(self.set_available_labels)
        worker.finished.connect(self.on_capture_closed)
        self.worker = worker
        worker.start()

    def stop_camera(self):
        if self.worker:
            self.stop.setEnabled(False)
            self.confirm.setEnabled(False)
            self.camera_status.setText("Stopping")
            self.worker.stop()

    def on_capture_failure(self, error):
        self.capture_failed = True
        self.camera_status.setText("Capture unavailable")
        self.preview.message.setText("Capture unavailable")
        self.preview.show_image(QImage())
        self.recognition_status.setText(error)

    def on_capture_closed(self):
        if self.worker:
            if not self.capture_failed:
                self.poll_preview()
            self.worker.deleteLater()
            self.worker = None
        if not self.capture_failed:
            self.camera_status.setText("Replay complete" if self.is_replay else "Camera off")
            self.recognition_status.setText("Review or finalize your sequence")
            if not self.is_replay:
                self.preview.message.setText("Camera is off")
                self.preview.show_image(QImage())
        self.start.setEnabled(True)
        self.open.setEnabled(True)
        self.stop.setEnabled(False)
        self.confirm.setEnabled(False)
        self.finish_close()

    def poll_preview(self):
        if not self.worker or self.capture_failed:
            return
        update = self.worker.latest()
        if not update:
            return
        self.preview.show_image(update.image)
        self.candidate.setText(update.candidate or "—")
        self.confidence.setText(f"{update.confidence:.0%} confidence" if update.candidate else "No score")
        self.progress.setValue(round(update.confidence * 100))
        self.recognition_status.setText(update.status)
        self.confirm.setEnabled(update.ready and not self.worker.stopping.is_set())

    def set_available_labels(self, values):
        self.available_labels = values

    def show_vocabulary(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Supported signs")
        dialog.resize(530, 325)
        layout = QVBoxLayout(dialog)
        layout.addWidget(label("Alphabet", "section"))
        letters = "  ".join(token for token in self.available_labels if letter(token))
        layout.addWidget(label(letters, "muted"))
        layout.addWidget(label("Word signs", "section"))
        words = output_box("words", "", 125)
        words.setPlainText(" · ".join(token for token in self.available_labels if not letter(token)))
        layout.addWidget(words)
        note = label("ME is the lexical first-person sign. I is the alphabet letter.", "muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addWidget(button("Close", dialog.accept))
        dialog.exec()

    def accept(self, generation, token):
        if generation != self.generation or self.closing:
            return
        before = len(self.draft.tokens)
        self.draft.append(token)
        if len(self.draft.tokens) != before:
            self.revision += 1
            self.notice.setText("Added word boundary." if token == "|" else f"Added {token}.")
            self.sync_draft()

    def undo_token(self):
        if self.draft.tokens:
            self.draft.undo()
            self.revision += 1
            self.sync_draft()
            self.notice.setText("Removed last token.")

    def clear_draft(self):
        self.generation += 1
        self.revision += 1
        self.command("reset", self.generation)
        self.confirm.setEnabled(False)
        self.draft.clear()
        self.sync_draft()
        self.notice.setText("Draft cleared.")

    def sync_draft(self):
        def update(widget, text):
            if widget.toPlainText() != text:
                widget.setPlainText(text)
                bar = widget.verticalScrollBar()
                bar.setValue(bar.maximum())

        update(self.raw, self.draft.raw)
        update(self.words, " ".join(self.draft.words))
        update(self.english, self.draft.english or "")
        active = bool(self.draft.tokens)
        for control in (self.undo, self.clear, self.boundary, self.copy):
            control.setEnabled(active)
        self.finalize.setEnabled(active and self.refinement is None)
        self.speak.setEnabled(bool(self.draft.english))

    def finish_sentence(self):
        if not self.draft.tokens or self.refinement is not None or self.closing:
            return
        self.refinement = RefinementThread(self.draft.tokens, self.revision, self.refiner, self)
        self.refinement.result.connect(self.apply_english)
        self.refinement.failure.connect(self.refinement_error)
        self.refinement.finished.connect(self.refinement_done)
        self.refinement.start()
        self.sync_draft()

    def apply_english(self, revision, text):
        if revision == self.revision:
            self.draft.english = text
            self.sync_draft()
            self.notice.setText("Sentence ready." if text else "English unavailable. Raw signs are still editable.")

    def refinement_error(self, revision, error):
        if revision == self.revision:
            self.notice.setText(error)

    def refinement_done(self):
        self.refinement.deleteLater()
        self.refinement = None
        self.sync_draft()
        self.finish_close()

    def copy_text(self):
        text = self.draft.english or " ".join(self.draft.words)
        if text:
            QApplication.clipboard().setText(text)
            self.notice.setText("Copied.")

    def speak_text(self):
        executable = shutil.which("say")
        if executable and self.draft.english and self.speech.state() == QProcess.ProcessState.NotRunning:
            self.speech.start(executable, ["--", self.draft.english])

    def finish_close(self):
        if self.closing and self.worker is None and self.refinement is None:
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        self.closing = True
        if self.worker is not None or self.refinement is not None:
            self.stop_camera()
            event.ignore()
        else:
            if self.speech.state() != QProcess.ProcessState.NotRunning:
                self.speech.kill()
                self.speech.waitForFinished(100)
            event.accept()


@contextmanager
def macos_platform_plugins():
    """Keep hidden bundled platform plugins discoverable for this Qt session."""
    if sys.platform != "darwin":
        yield
        return

    bundled = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)) / "platforms"
    directory = QDir(str(bundled))
    visible = set(directory.entryList(["*.dylib"], QDir.Filter.Files))
    hidden = set(directory.entryList(["*.dylib"], QDir.Filter.Files | QDir.Filter.Hidden)) - visible
    if not hidden:
        yield
        return

    # Qt skips Finder-hidden files during discovery, although it can load their binaries.
    with TemporaryDirectory(prefix="asl-qt-") as root:
        platforms = Path(root) / "platforms"
        platforms.mkdir()
        for name in hidden:
            (platforms / name).symlink_to(bundled / name)
        QCoreApplication.addLibraryPath(root)
        try:
            yield
        finally:
            QCoreApplication.removeLibraryPath(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--refiner", help="Optional module:function receiving ordered glosses")
    args = parser.parse_args()
    with macos_platform_plugins():
        application = QApplication(sys.argv[:1])
        application.setApplicationName("ASL Recognition")
        window = Studio(args.camera, args.refiner)
        window.show()
        if args.video:
            QTimer.singleShot(0, lambda: window.start_source(str(args.video)))
        return application.exec()


if __name__ == "__main__":
    sys.exit(main())
