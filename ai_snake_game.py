import os
import random
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

# ----------------------------- Configuration -------------------------------

CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 640, 480

GRID_SIZE = 20          # grid is GRID_SIZE x GRID_SIZE cells
CELL_PIXELS = 25        # size of each cell in the game window
GAME_W = GRID_SIZE * CELL_PIXELS
GAME_H = GRID_SIZE * CELL_PIXELS

# Radius (in camera-frame pixels) your hand must move from center before
# a direction registers. Bigger = requires a more deliberate motion.
DEADZONE_RADIUS = 55

BASE_TICK_INTERVAL = 0.15   # seconds per snake move at score 0
MIN_TICK_INTERVAL = 0.06    # fastest the game will ever get
SPEEDUP_PER_POINT = 0.004   # tick interval shrinks by this much per point

# Colors (BGR, since OpenCV)
COLOR_BG = (30, 30, 30)
COLOR_GRID = (45, 45, 45)
COLOR_SNAKE_HEAD = (0, 220, 0)
COLOR_SNAKE_BODY = (0, 160, 0)
COLOR_FOOD = (0, 0, 230)
COLOR_TEXT = (255, 255, 255)

UP, DOWN, LEFT, RIGHT = (0, -1), (0, 1), (-1, 0), (1, 0)
OPPOSITE = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}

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


# ------------------------------- Game state ---------------------------------

class SnakeGame:
    def __init__(self):
        self.reset()

    def reset(self):
        cx, cy = GRID_SIZE // 2, GRID_SIZE // 2
        self.snake = [(cx - 1, cy), (cx - 2, cy), (cx - 3, cy)]
        self.direction = RIGHT
        self.pending_direction = RIGHT
        self.food = self._spawn_food()
        self.score = 0
        self.game_over = False
        self.last_tick = time.time()

    def _spawn_food(self):
        occupied = set(self.snake)
        while True:
            pos = (random.randrange(GRID_SIZE), random.randrange(GRID_SIZE))
            if pos not in occupied:
                return pos

    def set_requested_direction(self, direction):
        # Ignore requests that would reverse the snake directly into itself.
        if direction != OPPOSITE[self.direction]:
            self.pending_direction = direction

    def tick_interval(self):
        return max(MIN_TICK_INTERVAL, BASE_TICK_INTERVAL - self.score * SPEEDUP_PER_POINT)

    def step(self):
        if self.game_over:
            return
        now = time.time()
        if now - self.last_tick < self.tick_interval():
            return
        self.last_tick = now

        self.direction = self.pending_direction
        head_x, head_y = self.snake[0]
        dx, dy = self.direction
        new_head = (head_x + dx, head_y + dy)

        if not (0 <= new_head[0] < GRID_SIZE and 0 <= new_head[1] < GRID_SIZE):
            self.game_over = True
            return

        grow = new_head == self.food
        check_body = self.snake if grow else self.snake[:-1]
        if new_head in check_body:
            self.game_over = True
            return

        self.snake.insert(0, new_head)
        if grow:
            self.score += 1
            self.food = self._spawn_food()
        else:
            self.snake.pop()

    def draw(self):
        canvas = np.full((GAME_H, GAME_W, 3), COLOR_BG, dtype="uint8")
        for gx in range(0, GRID_SIZE + 1):
            x = gx * CELL_PIXELS
            cv2.line(canvas, (x, 0), (x, GAME_H), COLOR_GRID, 1)
        for gy in range(0, GRID_SIZE + 1):
            y = gy * CELL_PIXELS
            cv2.line(canvas, (0, y), (GAME_W, y), COLOR_GRID, 1)

        fx, fy = self.food
        cv2.rectangle(
            canvas,
            (fx * CELL_PIXELS + 2, fy * CELL_PIXELS + 2),
            ((fx + 1) * CELL_PIXELS - 2, (fy + 1) * CELL_PIXELS - 2),
            COLOR_FOOD, -1,
        )

        for i, (sx, sy) in enumerate(self.snake):
            color = COLOR_SNAKE_HEAD if i == 0 else COLOR_SNAKE_BODY
            cv2.rectangle(
                canvas,
                (sx * CELL_PIXELS + 1, sy * CELL_PIXELS + 1),
                ((sx + 1) * CELL_PIXELS - 1, (sy + 1) * CELL_PIXELS - 1),
                color, -1,
            )

        cv2.putText(canvas, f"Score: {self.score}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2)

        if self.game_over:
            cv2.putText(canvas, "GAME OVER", (GAME_W // 2 - 110, GAME_H // 2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.putText(canvas, "press 'r' to restart", (GAME_W // 2 - 120, GAME_H // 2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1)

        return canvas


# ---------------------------- Gesture -> direction ---------------------------

def direction_from_landmarks(landmarks_px, frame_w, frame_h):
    """Return (direction_or_None, hand_center_px) from the hand's centroid
    relative to the frame center. direction is None if inside the deadzone."""
    hand_x = sum(p[0] for p in landmarks_px) / len(landmarks_px)
    hand_y = sum(p[1] for p in landmarks_px) / len(landmarks_px)

    center_x, center_y = frame_w / 2, frame_h / 2
    dx, dy = hand_x - center_x, hand_y - center_y

    if (dx ** 2 + dy ** 2) ** 0.5 < DEADZONE_RADIUS:
        return None, (int(hand_x), int(hand_y))

    if abs(dx) > abs(dy):
        direction = RIGHT if dx > 0 else LEFT
    else:
        direction = DOWN if dy > 0 else UP
    return direction, (int(hand_x), int(hand_y))


def draw_joystick_overlay(frame, hand_px):
    h, w, _ = frame.shape
    center = (w // 2, h // 2)
    cv2.circle(frame, center, DEADZONE_RADIUS, (255, 0, 255), 2)
    if hand_px is not None:
        cv2.line(frame, center, hand_px, (255, 0, 255), 2)
        cv2.circle(frame, hand_px, 8, (0, 255, 255), cv2.FILLED)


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

    game = SnakeGame()
    frame_idx = 0
    print("AI Snake Game running. Move your hand to steer. 'r' = restart, 'q' = quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            frame_idx += 1
            result = landmarker.detect_for_video(mp_image, frame_idx)

            hand_px = None
            if result.hand_landmarks:
                landmarks_px = [(int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]]
                draw_hand_skeleton(frame, landmarks_px)
                direction, hand_px = direction_from_landmarks(landmarks_px, w, h)
                if direction is not None:
                    game.set_requested_direction(direction)

            draw_joystick_overlay(frame, hand_px)
            game.step()

            cv2.imshow("AI Snake Game", game.draw())
            cv2.imshow("Camera - gesture control", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r') and game.game_over:
                game.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
