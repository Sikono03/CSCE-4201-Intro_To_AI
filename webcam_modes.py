"""Webcam controls for paused alphabet, word, and sentence sessions."""

from textwrap import wrap

from sequence_mode import Phase, SegmentRecognizer, Transcript, mode_labels


class ModeSession:
    def __init__(self, mode, load, refiner, settings):
        self.load = load
        self.refiner = refiner
        self.settings = settings
        self.transcripts = {}
        self.message = ""
        self.switch(mode)

    def switch(self, mode):
        predictor, title, defaults = self.load(mode)
        labels = mode_labels(predictor.labels, mode)
        if not labels:
            raise ValueError(f"The selected model supplies no {mode} labels")
        self.segment = SegmentRecognizer(predictor, labels, **{**defaults, **self.settings})
        self.title = title
        self.mode = mode
        self.transcript = self.transcripts.setdefault(mode, Transcript(mode))
        self.message = ""

    def record(self, token):
        if self.transcript.add(token):
            print("Recognized:", self.transcript.raw, flush=True)
            self.message = f"Accepted {token}"

    def frame(self, vector, visible):
        token = self.segment.update(vector, visible)
        if token is not None:
            self.record(token)

    def finish(self, *, replay=False):
        if replay:
            self.record(self.segment.finish())
        try:
            output = self.transcript.finalize(self.refiner if self.mode == "sentence" else None)
        except Exception as error:
            self.message = "English unavailable. Raw glosses retained."
            print(f"Refiner error: {error}", flush=True)
            return
        if output:
            self.message = ""
            print(f"Final output: {output}", flush=True)
        elif self.mode == "sentence" and self.transcript.raw:
            self.message = "No English refinement. Raw glosses retained."

    def key(self, key):
        desired = {ord("a"): "alphabet", ord("w"): "vocabulary", ord("s"): "sentence"}.get(key)
        if desired and desired != self.mode:
            try:
                self.switch(desired)
            except (OSError, ValueError, RuntimeError) as error:
                self.message = str(error)
        elif key in (10, 13):
            self.finish()
        elif key in (8, 127):
            self.transcript.remove()
            self.message = ""
        elif key in (ord("r"), ord("c")):
            self.transcript.clear()
            self.segment.reset()
            self.message = ""
        elif key == ord(" ") and self.mode == "alphabet":
            self.transcript.space()
        elif key in (ord("f"), ord(" ")):
            self.record(self.segment.confirm())

    def lines(self):
        segment, transcript = self.segment, self.transcript
        status = segment.phase.value
        if segment.phase == Phase.CANDIDATE and segment.manual:
            status = "Candidate, press F to confirm"
        if segment.prediction:
            candidate = segment.prediction.candidate
            if candidate == "ME" and self.mode != "alphabet":
                candidate = "ME (I/ME)"
            status += f" | {candidate} {segment.prediction.confidence:.0%}"
        boundary = "Space boundary" if self.mode == "alphabet" else "Space confirm"
        raw_label = "Spelling" if self.mode == "alphabet" else "Raw glosses"
        lines = [f"{self.mode.capitalize()} | {self.title}", status,
                 f"{raw_label}: {transcript.raw or '(empty)'}"]
        if transcript.output:
            lines.append(f"Final: {transcript.output}")
        elif self.message:
            lines.append(self.message)
        lines.extend(["A alphabet | W words | S sentence | F confirm",
                      f"{boundary} | Enter finalize | Del undo | R reset | Q quit"])
        display = []
        for line in lines:
            parts = wrap(line, width=64)
            if len(parts) > 2:
                parts = ["... " + parts[-2], parts[-1]]
            display.extend(parts)
        return display
