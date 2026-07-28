"""
Gesture-Controlled Mouse
-------------------------
Move your mouse cursor with your index finger, left-click with a
thumb+index pinch, right-click with a thumb+middle pinch, and scroll by
holding an open palm and moving your hand up/down.

Tech stack:
  - OpenCV        -> webcam capture + preview window
  - MediaPipe     -> pretrained ML hand-landmark model, via the modern
                     Tasks API (the "AI"/computer vision core: detects
                     21 3D landmarks per hand)
  - PyAutoGUI     -> drives the real OS mouse cursor

Controls
--------
- Move    : point with your index finger only (other fingers curled).
- Left click : pinch thumb + index finger tips together.
- Right click: pinch thumb + middle finger tips together.
- Scroll  : open all 5 fingers and move your hand up/down.
- Quit    : press 'q' with the preview window focused.

Setup
-----
    pip install -r requirements.txt
    python gesture_mouse.py

The first run downloads a small (~8 MB) hand-tracking model file
(hand_landmarker.task) next to this script and reuses it after that.

Notes
-----
- Needs a physical webcam, a desktop session, and internet access on
  first run only (to fetch the model file). Won't run headless.
- macOS: grant your terminal/IDE both Camera and Accessibility
  permissions in System Settings > Privacy & Security, or moves/clicks
  will silently fail.
- Linux: PyAutoGUI needs an X11 session (Wayland support is limited).
"""

import math
import os
import time
import urllib.request
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
import pyautogui

# ----------------------------- Configuration -------------------------------

CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 640, 480

# Pixels cropped from each webcam-frame edge before mapping to the screen.
# Lets you reach every screen corner without straining to reach the very
# edge of the camera's field of view.
FRAME_MARGIN = 100

# Higher = smoother but laggier cursor motion. Must be in (0, 1).
SMOOTHING = 0.55

# Pixel distance (in webcam-frame coordinates) below which two fingertips
# count as "pinched" together.
CLICK_DISTANCE = 35

# Minimum seconds between two clicks of the same kind, so holding a pinch
# doesn't fire dozens of clicks in a row.
CLICK_COOLDOWN = 0.4

# Scroll "ticks" produced per pixel of vertical hand motion.
SCROLL_SENSITIVITY = 4
SCROLL_HISTORY_LEN = 5

pyautogui.FAILSAFE = False  # we use our own 'q'-to-quit instead
pyautogui.PAUSE = 0         # remove PyAutoGUI's default 0.1s delay per call
SCREEN_W, SCREEN_H = pyautogui.size()

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand-tracking model (one-time, ~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


# ------------------------------ Hand tracking -------------------------------

FINGER_TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_PIPS = {"thumb": 2, "index": 6, "middle": 10, "ring": 14, "pinky": 18}


def fingers_up(landmarks, handedness_label):
    """Return {finger_name: True/False} for whether each finger is extended."""
    up = {}
    # Thumb moves sideways, not up/down, so we compare x instead of y.
    # Direction flips depending on which hand is showing.
    if handedness_label == "Right":
        up["thumb"] = landmarks[FINGER_TIPS["thumb"]][0] < landmarks[FINGER_PIPS["thumb"]][0]
    else:
        up["thumb"] = landmarks[FINGER_TIPS["thumb"]][0] > landmarks[FINGER_PIPS["thumb"]][0]
    # Other four fingers: tip above its pip joint (smaller y = higher up).
    for name in ("index", "middle", "ring", "pinky"):
        up[name] = landmarks[FINGER_TIPS[name]][1] < landmarks[FINGER_PIPS[name]][1]
    return up


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def draw_hand_skeleton(frame, landmarks_px):
    for conn in HAND_CONNECTIONS:
        cv2.line(frame, landmarks_px[conn.start], landmarks_px[conn.end], (0, 200, 0), 2)
    for (x, y) in landmarks_px:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


# --------------------------------- Main loop --------------------------------

def main():
    ensure_model()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check CAM_INDEX or camera permissions.")

    prev_x, prev_y = SCREEN_W / 2, SCREEN_H / 2
    last_left_click = last_right_click = 0.0
    scroll_history = deque(maxlen=SCROLL_HISTORY_LEN)
    prev_time = time.time()
    frame_idx = 0

    print("Gesture mouse running. Focus the preview window and press 'q' to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # mirror so hand motion feels natural
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            frame_idx += 1
            result = landmarker.detect_for_video(mp_image, frame_idx)

            cv2.rectangle(
                frame,
                (FRAME_MARGIN, FRAME_MARGIN),
                (w - FRAME_MARGIN, h - FRAME_MARGIN),
                (255, 0, 255),
                2,
            )

            if result.hand_landmarks:
                handedness = result.handedness[0][0].category_name
                lm = [(int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]]
                draw_hand_skeleton(frame, lm)

                up = fingers_up(lm, handedness)

                index_tip = lm[FINGER_TIPS["index"]]
                thumb_tip = lm[FINGER_TIPS["thumb"]]
                middle_tip = lm[FINGER_TIPS["middle"]]

                only_index = up["index"] and not up["middle"] and not up["ring"] and not up["pinky"]
                all_open = all(up.values())

                # ---- Move mode: index finger extended alone ----
                if only_index:
                    x = np.interp(index_tip[0], (FRAME_MARGIN, w - FRAME_MARGIN), (0, SCREEN_W))
                    y = np.interp(index_tip[1], (FRAME_MARGIN, h - FRAME_MARGIN), (0, SCREEN_H))
                    curr_x = prev_x + (x - prev_x) * (1 - SMOOTHING)
                    curr_y = prev_y + (y - prev_y) * (1 - SMOOTHING)
                    pyautogui.moveTo(curr_x, curr_y)
                    prev_x, prev_y = curr_x, curr_y
                    cv2.circle(frame, index_tip, 10, (0, 255, 0), cv2.FILLED)

                # ---- Left click: thumb + index pinch ----
                if distance(thumb_tip, index_tip) < CLICK_DISTANCE:
                    now = time.time()
                    if now - last_left_click > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_left_click = now
                    cv2.circle(frame, index_tip, 15, (0, 0, 255), cv2.FILLED)

                # ---- Right click: thumb + middle pinch ----
                if distance(thumb_tip, middle_tip) < CLICK_DISTANCE:
                    now = time.time()
                    if now - last_right_click > CLICK_COOLDOWN:
                        pyautogui.click(button="right")
                        last_right_click = now
                    cv2.circle(frame, middle_tip, 15, (255, 0, 0), cv2.FILLED)

                # ---- Scroll: open palm, vertical hand motion ----
                if all_open:
                    scroll_history.append(index_tip[1])
                    if len(scroll_history) == scroll_history.maxlen:
                        delta = scroll_history[0] - scroll_history[-1]
                        if abs(delta) > 4:
                            pyautogui.scroll(int(delta * SCROLL_SENSITIVITY / scroll_history.maxlen))
                else:
                    scroll_history.clear()

            # FPS overlay
            now = time.time()
            fps = 1 / (now - prev_time) if now != prev_time else 0
            prev_time = now
            cv2.putText(
                frame, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )

            cv2.imshow("Gesture Mouse - press 'q' to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
