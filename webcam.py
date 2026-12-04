import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from demo_models import PRESETS, resolve_preset
from landmarks import N_LANDMARKS, make_holistic, normalize, process_frame, mp_holistic, mp_drawing, SEQ_LEN
from nlp_interface import load_refiner, render_signs
from predict import LiveRecognition, Predictor


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Recognize isolated ASL signs with a local model.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path, help="replay a video through the live recognition loop")
    parser.add_argument("--headless", action="store_true", help="replay without opening a preview window")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--preset", choices=PRESETS, help="choose the 14-class or five-class model")
    model.add_argument("--model", help="path to a trained Keras model")
    parser.add_argument("--labels", help="label JSON for an explicit --model")
    parser.add_argument("--run-dir", type=Path, help="use a different local run for --preset improved")
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--check-model", action="store_true", help="load and probe the model without opening a camera")
    check.add_argument("--check-camera", action="store_true", help="read one camera frame without displaying or saving it")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--smoothing", type=int, default=3)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--refiner", help="optional module:function receiving a list of glosses")
    args = parser.parse_args(argv)
    if args.headless and not args.video:
        parser.error("--headless requires --video")
    if args.labels and args.preset:
        parser.error("Presets supply their own labels. Use --model for a custom label map.")
    if args.run_dir and args.preset != "improved":
        parser.error("--run-dir requires --preset improved")
    if args.check_camera and (args.video or args.model or args.preset):
        parser.error("--check-camera uses --camera and needs no model or video")
    if args.check_model and (args.video or not (args.model or args.preset)):
        parser.error("--check-model requires a model or preset and needs no video")
    return parser, args


def check_camera(index):
    capture = cv2.VideoCapture(index)
    try:
        if capture.isOpened():
            success, frame = capture.read()
            if success:
                print(f"Camera {index} returned one {frame.shape[1]} × {frame.shape[0]} frame.")
                return
        raise RuntimeError(f"Could not read camera {index}. Check Camera permissions in docs/demo_guide.md.")
    finally:
        capture.release()


def check_model(predictor):
    raw = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
    raw[11:13] = [[0.4, 0.5, 0.], [0.6, 0.5, 0.]]
    raw[54:, :2] = [0.55, 0.4]
    raw[63, :2] = [0.55, 0.35]
    # Synthetic smoke input validates the wiring without exercising recognition accuracy.
    sequence = np.repeat(normalize(raw)[None, :], SEQ_LEN, axis=0)
    prediction = predictor.predict(sequence, threshold=0.)
    print(f"Model check passed: {sequence.shape} input, {len(predictor.labels)} outputs.")
    print("Label order:", ", ".join(predictor.labels))
    print(f"Synthetic probe produced a finite score ({prediction.confidence:.4f}).")


def main():
    parser, args = parse_args()
    title = "ASL landmarks"
    try:
        if args.check_camera:
            check_camera(args.camera)
            return
        if args.preset:
            preset = resolve_preset(args.preset, args.run_dir)
            predictor = Predictor.load(preset.checkpoint, preset.labels)
            title = preset.title
        else:
            predictor = Predictor.load(args.model, args.labels or "data/labels.json") if args.model else None
        if predictor:
            print(f"{title}: {', '.join(predictor.labels)}", flush=True)
        if args.check_model:
            check_model(predictor)
            return
        live = LiveRecognition(predictor, args.threshold, args.smoothing, args.stride)
        refiner = load_refiner(args.refiner) if args.refiner else None
    except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as error:
        parser.exit(1, f"{error}\n")

    output = render_signs([])
    source = str(args.video) if args.video else args.camera
    capture = cv2.VideoCapture(source)
    frames_seen = 0
    try:
        if not capture.isOpened():
            parser.exit(1, f"Could not open capture source {source}. Check the path or camera permissions.\n")
        with make_holistic(static=False) as holistic:
            while True:
                ok, frame = capture.read()
                if not ok:
                    if args.video:
                        if not frames_seen:
                            parser.exit(1, "The video contains no decodable frames.\n")
                        break
                    parser.exit(1, "Camera stopped delivering frames.\n")
                frames_seen += 1
                res, vector = process_frame(frame, holistic)
                visible = bool(np.any(vector[99:]))
                if live.update(vector, visible):
                    try:
                        output = render_signs(live.signs, refiner)
                    except Exception as error:
                        print(f"Refiner error: {error}", flush=True)
                        output = render_signs(live.signs)
                    print("Recognized signs:", output.raw_text, flush=True)
                    if output.refined_english:
                        print("Refined English:", output.refined_english, flush=True)
                if args.headless:
                    continue
                for landmarks, connections in [
                    (res.pose_landmarks, mp_holistic.POSE_CONNECTIONS),
                    (res.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS),
                    (res.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS),
                ]:
                    if landmarks:
                        mp_drawing.draw_landmarks(frame, landmarks, connections)
                frame = cv2.flip(frame, 1)
                current = live.prediction
                status = "No hand or person" if not visible else "Collecting frames"
                if current:
                    status = f"{current.sign or 'Uncertain'} ({current.confidence:.2f})"
                lines = [f"Buffer {len(live.frames)}/{SEQ_LEN}  {status}",
                         f"Raw signs: {' '.join(output.signs[-8:])}"]
                if output.refined_english:
                    lines.append(f"Refined English: {output.refined_english[:50]}")
                for index, line in enumerate(lines):
                    cv2.putText(frame, line, (10, 30 + 29 * index),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow(title, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    live.reset()
                    output = render_signs([])
                if key == ord("r") and len(live.frames) == SEQ_LEN:
                    path = Path("data/webcam") / f"sample_{time.time_ns()}.npy"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, np.stack(live.frames))
                    print("Saved", path)
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        if not args.headless:
            cv2.destroyAllWindows()
    if args.headless:
        print(f"Processed {frames_seen} video frames. Raw signs: {output.raw_text or '(none accepted)'}")


if __name__ == "__main__":
    main()
