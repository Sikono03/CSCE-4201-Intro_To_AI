import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from landmarks import make_holistic, results_to_raw, normalize, mp_holistic, mp_drawing, SEQ_LEN
from nlp_interface import load_refiner, render_signs
from predict import LiveRecognition, Predictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path, help="replay a video through the live recognition loop")
    parser.add_argument("--headless", action="store_true", help="replay without opening a preview window")
    parser.add_argument("--model", help="optional trained Keras model")
    parser.add_argument("--labels", default="data/labels.json")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--smoothing", type=int, default=3)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--refiner", help="optional module:function receiving a list of glosses")
    args = parser.parse_args()
    if args.headless and not args.video:
        parser.error("--headless requires --video")

    predictor = Predictor.load(args.model, args.labels) if args.model else None
    live = LiveRecognition(predictor, args.threshold, args.smoothing, args.stride)
    refiner = load_refiner(args.refiner) if args.refiner else None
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
                res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                vector = normalize(results_to_raw(res))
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
                cv2.imshow("ASL landmarks", frame)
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
