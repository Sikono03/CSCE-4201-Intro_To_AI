import argparse, json, time
from collections import deque
from pathlib import Path
import cv2, numpy as np
from landmarks import (make_holistic, results_to_raw, normalize, mp_holistic,
                       mp_drawing, SEQ_LEN, FEATURES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", help="optional trained Keras model")
    ap.add_argument("--labels", default="data/labels.json")
    args = ap.parse_args()

    model, labels = None, None
    if args.model:
        from tensorflow import keras
        model = keras.models.load_model(args.model)
        labels = json.load(open(args.labels))

    buffer = deque(maxlen=SEQ_LEN)
    cap = cv2.VideoCapture(args.camera)
    pred_text = ""
    with make_holistic(static=False) as holistic:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            for lms, conn in [(res.pose_landmarks, mp_holistic.POSE_CONNECTIONS),
                              (res.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS),
                              (res.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)]:
                if lms:
                    mp_drawing.draw_landmarks(frame, lms, conn)

            buffer.append(normalize(results_to_raw(res)))
            if model is not None and len(buffer) == SEQ_LEN:
                probs = model.predict(np.expand_dims(np.stack(buffer), 0), verbose=0)[0]
                pred_text = f"{labels[int(probs.argmax())]} ({probs.max():.2f})"

            cv2.putText(frame, f"buffer {len(buffer)}/{SEQ_LEN}  {pred_text}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("ASL landmarks", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r") and len(buffer) == SEQ_LEN:
                Path("data/webcam").mkdir(parents=True, exist_ok=True)
                f = f"data/webcam/sample_{int(time.time())}.npy"
                np.save(f, np.stack(buffer)); print("saved", f)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()