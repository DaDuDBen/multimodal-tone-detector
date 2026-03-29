"""Video processing module.

Uses MediaPipe Face Mesh (468 landmarks) for face detection and
geometry-based emotion estimation. Falls back gracefully to neutral
when no face is detected.
"""
import time
import queue
import math
import threading
import cv2
import numpy as np
import mediapipe as mp

# --- Module-Level State ---
# Holds the latest RGB frame for the Streamlit dashboard to display.
frame_queue = queue.Queue()

__all__ = [
    "run_video_loop",
    "frame_queue",
    "_estimate_emotion",
    "_estimate_emotion_mediapipe",
]


# ------------------------------------------------------------------ #
#  LEGACY heuristic (kept for backward compat, not used in live mode) #
# ------------------------------------------------------------------ #

def _estimate_emotion(face_roi: np.ndarray) -> tuple[str, float]:
    """Estimates emotion from a cropped BGR face region using brightness/contrast."""
    if face_roi.size == 0:
        return "neutral", 0.65

    gray = cv2.resize(cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY), (48, 48))
    mean_brightness = np.mean(gray)
    std_contrast = np.std(gray)

    if std_contrast > 60:
        return "surprise", 0.55
    elif mean_brightness > 140:
        return "happy", 0.60
    elif mean_brightness < 80:
        return "sad", 0.55
    else:
        return "neutral", 0.65


# ------------------------------------------------------------------ #
#  3-D MediaPipe geometry helpers                                     #
# ------------------------------------------------------------------ #

def _dist3d(lm, i, j):
    """True 3-D Euclidean distance between two landmarks."""
    dx = lm[i].x - lm[j].x
    dy = lm[i].y - lm[j].y
    dz = lm[i].z - lm[j].z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _estimate_emotion_mediapipe(landmarks, image_shape) -> tuple[str, float]:
    """
    Classify emotion from MediaPipe Face Mesh landmarks using geometric
    ratios.  Detects: happy, surprise, angry, sad, neutral.

    Returns (label, confidence).
    """
    lm = landmarks.landmark

    # --- core distances (all scale-invariant via face_width) ---
    mouth_width  = _dist3d(lm, 61, 291)       # left ↔ right mouth corner
    mouth_open   = _dist3d(lm, 13, 14)         # upper ↔ lower lip centre
    face_width   = _dist3d(lm, 234, 454)       # left ↔ right cheek

    smile_ratio      = mouth_width / face_width if face_width > 0 else 0.0
    mouth_open_ratio = mouth_open  / face_width if face_width > 0 else 0.0

    eye_h  = _dist3d(lm, 159, 145)             # upper ↔ lower eyelid
    eye_w  = _dist3d(lm, 33, 133)              # inner ↔ outer eye corner
    eye_open = eye_h / eye_w if eye_w > 0 else 0.0

    # Brow-to-eye vertical gap (negative = brow above eye, more negative = higher)
    brow_eye_gap = lm[70].y - lm[159].y

    # --- NEW: angry / sad geometry ---

    # Inner-brow pinch: distance between left inner brow (285) and right
    # inner brow (55), normalised by face width.  Smaller = brows pulled
    # together (furrowing / frowning).
    brow_pinch = _dist3d(lm, 55, 285)
    brow_pinch_ratio = brow_pinch / face_width if face_width > 0 else 0.5

    # Mouth-corner droop: average Y of mouth corners vs Y of lower lip
    # centre.  Positive = corners are lower than lip centre (frown).
    corner_avg_y = (lm[61].y + lm[291].y) / 2.0
    mouth_corner_droop = corner_avg_y - lm[14].y   # positive = frown

    # --- rules (checked in order, first match wins) ---

    # 1. Wide smile + mouth open  →  happy
    if mouth_open_ratio > 0.08 and smile_ratio > 0.44:
        return "happy", 0.82

    # 2. Mouth wide open (without big smile)  →  surprise
    if mouth_open_ratio > 0.12:
        return "surprise", 0.78

    # 3. Broad smile, mouth mostly closed  →  happy
    if smile_ratio > 0.43:
        return "happy", 0.72

    # 4. Eyes wide open + brow raised high  →  surprise
    if eye_open > 0.32 and brow_eye_gap < -0.09:
        return "surprise", 0.68

    # 5. Angry: brows furrowed (pinched together) + lowered toward eyes
    #    + mouth closed tight.  Typical resting brow_pinch_ratio ~ 0.18-0.22.
    if brow_pinch_ratio < 0.15 and brow_eye_gap > -0.03 and mouth_open_ratio < 0.05:
        return "angry", 0.72

    # 6. Sad: mouth corners turned downward + relatively narrow mouth
    if mouth_corner_droop > 0.005 and smile_ratio < 0.34:
        return "sad", 0.68

    # 7. Sad fallback: very narrow compressed mouth
    if smile_ratio < 0.28:
        return "sad", 0.60

    # 8. Everything else  →  neutral
    return "neutral", 0.65


# ------------------------------------------------------------------ #
#  Main video capture loop (runs in a background thread)              #
# ------------------------------------------------------------------ #

def run_video_loop(
    video_queue: queue.Queue,
    stop_event: threading.Event,
    camera_index: int = 0,
    show_preview: bool = True,
):
    """
    Captures webcam frames, runs MediaPipe Face Mesh, estimates emotion,
    and pushes results to *video_queue* (1 FPS analysis) and *frame_queue*
    (every frame, for the Streamlit dashboard).

    If *show_preview* is True an OpenCV window is opened showing the mesh
    overlay and the current emotion label — useful for CLI debugging.
    """
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing   = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[!] Error: could not open camera {camera_index}")
        return

    print(f"[*] Video loop started (camera={camera_index}, preview={show_preview})")
    last_analysis_time = 0.0

    # Persist the latest emotion across frames so the overlay stays visible
    # even between 1-second analysis ticks.
    current_emotion = "neutral"
    current_confidence = 0.0

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        try:
            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue

                now = time.time()

                # Resize to 480 px wide for consistency
                h, w = frame.shape[:2]
                new_w = 480
                new_h = int(h * (new_w / w))
                small = cv2.resize(frame, (new_w, new_h))

                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb)

                should_analyze = (now - last_analysis_time) >= 1.0

                if results.multi_face_landmarks:
                    lms = results.multi_face_landmarks[0]

                    if should_analyze:
                        current_emotion, current_confidence = (
                            _estimate_emotion_mediapipe(lms, small.shape)
                        )
                        video_queue.put({
                            "emotion": current_emotion,
                            "confidence": current_confidence,
                            "timestamp": now,
                        })
                        last_analysis_time = now

                    # Draw mesh on the BGR copy (for cv2.imshow)
                    if show_preview:
                        mp_drawing.draw_landmarks(
                            image=small,
                            landmark_list=lms,
                            connections=mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=(
                                mp.solutions.drawing_styles
                                .get_default_face_mesh_tesselation_style()
                            ),
                        )
                else:
                    # No face detected
                    if should_analyze:
                        current_emotion = "neutral"
                        current_confidence = 0.0
                        video_queue.put({
                            "emotion": "neutral",
                            "confidence": 0.0,
                            "timestamp": now,
                        })
                        last_analysis_time = now

                # --- preview window ---
                if show_preview:
                    label = f"{current_emotion.upper()} ({current_confidence:.0%})"
                    colour = (0, 200, 0) if current_emotion == "happy" else (
                        (0, 180, 255) if current_emotion == "surprise" else
                        (255, 100, 100) if current_emotion == "sad" else
                        (200, 200, 200)
                    )
                    cv2.putText(small, label, (15, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)

                    if not results.multi_face_landmarks:
                        cv2.putText(small, "NO FACE", (15, 70),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (0, 0, 255), 2)

                    cv2.imshow("Tone Detector — Face Mesh", small)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stop_event.set()
                        break

                # Push latest RGB frame to the dashboard queue
                while not frame_queue.empty():
                    try:
                        frame_queue.get_nowait()
                    except queue.Empty:
                        break
                frame_queue.put(rgb)

        except Exception as e:
            print(f"[!] Video loop error: {e}")
        finally:
            print("[*] Releasing camera...")
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()


# ------------------------------------------------------------------ #
#  Standalone test                                                    #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    print("[*] Standalone Face Mesh test — press 'q' in the preview window to quit")
    q = queue.Queue()
    ev = threading.Event()
    try:
        run_video_loop(q, ev, camera_index=0, show_preview=True)
    except KeyboardInterrupt:
        ev.set()
