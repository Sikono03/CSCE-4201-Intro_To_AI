import cv2
import numpy as np
import mediapipe as mp

SEQ_LENGTH = 40
N_LANDMARKS = 33 + 21 + 21
FEATURES = N_LANDMARKS * 3

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def make_holistic(static=False, model_complexity=1, smooth_landmarks=True, enable_segmentation=False, smooth_segmentation=True, refine_face_landmarks=False):
    return mp_holistic.Holistic(
        static_image_mode=static,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    
def to_array(lms, n):
    """Convert landmarks to a numpy array."""
    if lms is None:
        return np.zeros((n, 3))
    else:
        return np.array([[lm.x, lm.y, lm.z] for lm in lms.landmark], dtype=np.float32)
    
    
def results_to_raw(results):
    """Convert mediapipe results to a numpy array."""
    face = to_array(results.face_landmarks, 33)
    pose = to_array(results.pose_landmarks, 33)
    left_hand = to_array(results.left_hand_landmarks, 21)
    right_hand = to_array(results.right_hand_landmarks, 21)
    
    return np.concatenate([face, pose, left_hand, right_hand], axis=0)

def normalize(raw):
    """Center on shoulder midpoint, scale by shoulder width. Returns flat (225,) vector.
    Makes features invariant to signer position and distance from camera."""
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
    """Uniformly sample/repeat frames so every video has exactly target_len frames."""
    seq = np.asarray(seq)
    idx = np.linspace(0, len(seq) - 1, target_len).round().astype(int)
    return seq[idx]


def extract_video(path, holistic, seq_len=SEQ_LEN):
    """Video file -> (seq_len, 225) array, or None if unreadable / no frames."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames.append(normalize(results_to_raw(res)))
    cap.release()
    if not frames:
        return None
    return resample(np.stack(frames), seq_len).astype(np.float32)
