import cv2
import mediapipe as mp
import numpy as np

SEQ_LEN = 30
N_LANDMARKS = 33 + 21 + 21
FEATURES = N_LANDMARKS * 3  # 225

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def make_holistic(static=False):
    return mp_holistic.Holistic(
        static_image_mode=static,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def _to_array(lms, n):
    if lms is None:
        return np.zeros((n, 3), dtype=np.float32)
    arr = np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float32)
    if arr.shape != (n, 3):
        return np.zeros((n, 3), dtype=np.float32)
    return arr


def results_to_raw(results):
    """MediaPipe results -> (75, 3) raw landmark array."""
    return np.concatenate([
        _to_array(results.pose_landmarks, 33),
        _to_array(results.left_hand_landmarks, 21),
        _to_array(results.right_hand_landmarks, 21),
    ])


def normalize(raw):
    """Center on shoulder midpoint, scale by shoulder width.

    Returns a flat (225,) vector, so features do not depend on where the
    signer stands or how far they are from the camera.
    """
    raw = np.asarray(raw, dtype=np.float32)
    pose = raw[:33]
    if not pose.any():
        return np.zeros(FEATURES, dtype=np.float32)
    center = (pose[11] + pose[12]) / 2
    scale = np.linalg.norm(pose[11, :2] - pose[12, :2])
    if scale < 1e-6:
        scale = 1.0
    out = np.zeros_like(raw)
    present = np.any(raw != 0, axis=1)
    out[present] = (raw[present] - center) / scale
    return out.flatten()


def resample(seq, target_len=SEQ_LEN):
    """Uniformly sample or repeat frames to exactly target_len frames."""
    seq = np.asarray(seq)
    idx = np.linspace(0, len(seq) - 1, target_len).round().astype(int)
    return seq[idx]


def process_frame(frame, holistic):
    """Use the same color conversion, ordering, and normalization in both paths."""
    results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return results, normalize(results_to_raw(results))


def extract_video(path, holistic, seq_len=SEQ_LEN, tracking_frames=None):
    """Video file -> (seq_len, 225) array, or None if no frames."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if tracking_frames else 0
        selected = None
        if tracking_frames and total > tracking_frames:
            selected = set(np.linspace(0, total - 1, tracking_frames).round().astype(int))
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if selected is None or index in selected:
                _, vec = process_frame(frame, holistic)
                if vec.shape != (FEATURES,):
                    vec = np.zeros(FEATURES, dtype=np.float32)
                frames.append(vec)
            index += 1
    finally:
        cap.release()
    if not frames:
        return None
    return resample(np.stack(frames), seq_len).astype(np.float32)
