import pygame
import sys
import json
import threading
import queue
import numpy as np
import pyaudio
import webrtcvad
import librosa
import tensorflow as tf
import tensorflow_hub as hub
from keras import models

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_PATH    = "voice_command_model.keras"
LABEL_MAP     = "label_map.json"
SAMPLE_RATE   = 16000
FRAME_MS      = 30          # VAD frame duration in ms (10, 20, or 30 only)
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)  # 480 samples per frame
VAD_MODE      = 3           # 0=least aggressive, 3=most aggressive (filters noise best)
SILENCE_LIMIT = 20          # frames of silence before cutting off recording
MIN_SPEECH    = 10          # minimum speech frames to trigger classification
CONFIDENCE    = 0.55        # minimum confidence to accept a prediction

# Grid config
GRID_COLS   = 15
GRID_ROWS   = 15
CELL_SIZE   = 50
MARGIN      = 2
WIN_W = GRID_COLS * (CELL_SIZE + MARGIN) + MARGIN
WIN_H = GRID_ROWS * (CELL_SIZE + MARGIN) + MARGIN + 100

# Colors
C_BG         = (15,  15,  25)
C_GRID_EMPTY = (30,  30,  50)
C_OBSTACLE   = (180, 60,  60)
C_OBSTACLE_B = (220, 80,  80)
C_TRAIL      = (50,  120, 200)
C_TRAIL_FADE = (30,  60,  120)
C_ROBOT      = (80,  220, 120)
C_ROBOT_B    = (40,  180, 80)
C_STATUS_BG  = (20,  20,  35)
C_TEXT       = (220, 220, 220)
C_TEXT_DIM   = (120, 120, 150)
C_CMD_ACTIVE = (80,  220, 120)
C_STOP       = (220, 100, 80)
C_LISTENING  = (255, 200, 50)
C_WHITE      = (255, 255, 255)

START_POS = (1, 1)

OBSTACLES = [
    (3, 0), (3, 1), (3, 2), (3, 3),
    (7, 2), (7, 3), (7, 4), (7, 5), (7, 6),
    (11, 1), (11, 2), (11, 3),
    (5, 7), (6, 7), (7, 7), (8, 7),
    (1, 10), (2, 10), (3, 10),
    (9, 10), (10, 10), (10, 11), (10, 12),
    (13, 5), (13, 6), (13, 7), (13, 8),
    (4, 13), (5, 13), (6, 13),
    (0, 5), (0, 6),
]

DIRECTION_MAP = {
    "forward"  : (0, -1),
    "backward" : (0,  1),
    "left"     : (-1, 0),
    "right"    : (1,  0),
    "stop"     : (0,  0),
    "go"       : None,
}
# ─────────────────────────────────────────────────────────────────────────────


# ── Load Models ──────────────────────────────────────────────────────────────
print("Loading YAMNet...")
yamnet = hub.load('https://tfhub.dev/google/yamnet/1')

print("Loading command classifier...")
classifier = models.load_model(MODEL_PATH)

print("Loading label map...")
with open(LABEL_MAP) as f:
    raw_map = json.load(f)
label_map = {int(k): v for k, v in raw_map.items()}

print("All models loaded.\n")
# ─────────────────────────────────────────────────────────────────────────────


# ── Audio Classification ──────────────────────────────────────────────────────
def classify_audio(audio_np):
    """Extract YAMNet embeddings and classify the command."""
    audio_np = librosa.util.fix_length(audio_np, size=SAMPLE_RATE)
    _, embeddings, _ = yamnet(audio_np)
    embedding = tf.reduce_mean(embeddings, axis=0).numpy().reshape(1, -1)
    probs     = classifier.predict(embedding, verbose=0)[0]
    cmd_idx   = np.argmax(probs)
    confidence = probs[cmd_idx]

    if confidence < CONFIDENCE:
        return None, confidence

    return label_map[cmd_idx], confidence
# ─────────────────────────────────────────────────────────────────────────────


# ── VAD Microphone Listener ───────────────────────────────────────────────────
def mic_listener(command_queue):
    """
    Continuously listens to the microphone.
    Uses WebRTC VAD to detect speech segments.
    When speech ends, classifies the audio and puts the command in the queue.
    """
    vad = webrtcvad.Vad(VAD_MODE)
    pa  = pyaudio.PyAudio()

    stream = pa.open(
        rate=SAMPLE_RATE,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=FRAME_SAMPLES
    )

    print("Microphone ready. Speak a command...")

    while True:
        frames        = []
        speech_frames = 0
        silence_count = 0
        recording     = False

        while True:
            frame = stream.read(FRAME_SAMPLES, exception_on_overflow=False)
            is_speech = vad.is_speech(frame, SAMPLE_RATE)

            if is_speech:
                frames.append(frame)
                speech_frames += 1
                silence_count  = 0
                recording      = True
            elif recording:
                frames.append(frame)
                silence_count += 1
                if silence_count > SILENCE_LIMIT:
                    break

        # only classify if enough speech was detected
        if speech_frames < MIN_SPEECH:
            continue

        # convert frames to numpy float array
        audio_bytes = b"".join(frames)
        audio_np    = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        # classify
        command, confidence = classify_audio(audio_np)
        if command:
            print(f"  Detected: '{command}' ({confidence*100:.1f}%)")
            command_queue.put((command, confidence))
        else:
            print(f"  Low confidence ({confidence*100:.1f}%) — ignored")
# ─────────────────────────────────────────────────────────────────────────────


# ── Robot ─────────────────────────────────────────────────────────────────────
class Robot:
    def __init__(self, start):
        self.pos      = list(start)
        self.trail    = []
        self.last_cmd = "none"
        self.confidence = 0.0
        self.stopped  = False

    def move(self, command, confidence=1.0):
        self.last_cmd   = command
        self.confidence = confidence

        if command == "go":
            self.pos     = list(START_POS)
            self.trail   = []
            self.stopped = False
            return

        if command == "stop":
            self.stopped = True
            return

        self.stopped = False
        delta = DIRECTION_MAP.get(command, (0, 0))
        if delta == (0, 0):
            return

        new_col = self.pos[0] + delta[0]
        new_row = self.pos[1] + delta[1]

        if not (0 <= new_col < GRID_COLS and 0 <= new_row < GRID_ROWS):
            return
        if (new_col, new_row) in OBSTACLES:
            return

        self.trail.append(tuple(self.pos))
        if len(self.trail) > 40:
            self.trail.pop(0)

        self.pos = [new_col, new_row]
# ─────────────────────────────────────────────────────────────────────────────


# ── Drawing ───────────────────────────────────────────────────────────────────
def cell_rect(col, row):
    x = MARGIN + col * (CELL_SIZE + MARGIN)
    y = MARGIN + row * (CELL_SIZE + MARGIN)
    return pygame.Rect(x, y, CELL_SIZE, CELL_SIZE)


def draw_grid(surface, robot):
    surface.fill(C_BG)

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            rect = cell_rect(col, row)
            if (col, row) in OBSTACLES:
                pygame.draw.rect(surface, C_OBSTACLE,   rect, border_radius=6)
                pygame.draw.rect(surface, C_OBSTACLE_B, rect, width=2, border_radius=6)
            else:
                pygame.draw.rect(surface, C_GRID_EMPTY, rect, border_radius=4)

    for i, (tc, tr) in enumerate(robot.trail):
        rect  = cell_rect(tc, tr)
        alpha = int(80 + 120 * (i / max(len(robot.trail), 1)))
        color = C_TRAIL if i == len(robot.trail) - 1 else C_TRAIL_FADE
        s = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
        pygame.draw.rect(s, (*color, alpha), s.get_rect(), border_radius=4)
        surface.blit(s, rect.topleft)

    rect = cell_rect(*robot.pos)
    pygame.draw.rect(surface, C_ROBOT,   rect, border_radius=8)
    pygame.draw.rect(surface, C_ROBOT_B, rect, width=3, border_radius=8)

    cx, cy = rect.centerx, rect.centery
    arrow_points = {
        "forward"  : [(cx, cy-14), (cx-8, cy+6),  (cx+8, cy+6)],
        "backward" : [(cx, cy+14), (cx-8, cy-6),  (cx+8, cy-6)],
        "left"     : [(cx-14, cy), (cx+6, cy-8),  (cx+6, cy+8)],
        "right"    : [(cx+14, cy), (cx-6, cy-8),  (cx-6, cy+8)],
    }
    if robot.last_cmd in arrow_points:
        pygame.draw.polygon(surface, C_WHITE, arrow_points[robot.last_cmd])
    else:
        pygame.draw.circle(surface, C_WHITE, (cx, cy), 6)


def draw_status(surface, font_large, font_small, robot, listening):
    bar_y    = GRID_ROWS * (CELL_SIZE + MARGIN) + MARGIN
    bar_rect = pygame.Rect(0, bar_y, WIN_W, 100)
    pygame.draw.rect(surface, C_STATUS_BG, bar_rect)
    pygame.draw.line(surface, (50, 50, 80), (0, bar_y), (WIN_W, bar_y), 2)

    # listening indicator
    mic_color = C_LISTENING if listening else C_TEXT_DIM
    mic_label = font_small.render("● LISTENING" if listening else "○ LISTENING", True, mic_color)
    surface.blit(mic_label, (WIN_W - mic_label.get_width() - 20, bar_y + 10))

    # last command
    cmd_color = C_STOP if robot.stopped else C_CMD_ACTIVE
    cmd_label = font_large.render(f"Command: {robot.last_cmd.upper()}", True, cmd_color)
    surface.blit(cmd_label, (20, bar_y + 10))

    # confidence bar
    if robot.confidence > 0:
        bar_w    = 200
        bar_rect2 = pygame.Rect(20, bar_y + 50, bar_w, 12)
        pygame.draw.rect(surface, (50, 50, 80), bar_rect2, border_radius=6)
        fill_w   = int(bar_w * robot.confidence)
        fill_rect = pygame.Rect(20, bar_y + 50, fill_w, 12)
        pygame.draw.rect(surface, C_CMD_ACTIVE, fill_rect, border_radius=6)
        conf_text = font_small.render(f"Confidence: {robot.confidence*100:.1f}%", True, C_TEXT_DIM)
        surface.blit(conf_text, (230, bar_y + 48))

    # position
    pos_text = font_small.render(f"Position: ({robot.pos[0]}, {robot.pos[1]})   |   ESC to quit", True, C_TEXT_DIM)
    surface.blit(pos_text, (20, bar_y + 74))
# ─────────────────────────────────────────────────────────────────────────────


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    screen     = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Voice-Commanded Robot Navigator")
    clock      = pygame.time.Clock()
    font_large = pygame.font.SysFont("Arial", 22, bold=True)
    font_small = pygame.font.SysFont("Arial", 16)

    robot         = Robot(START_POS)
    command_queue = queue.Queue()
    listening     = False

    # start mic listener in background thread
    mic_thread = threading.Thread(
        target=mic_listener,
        args=(command_queue,),
        daemon=True
    )
    mic_thread.start()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        # check for new voice command
        try:
            command, confidence = command_queue.get_nowait()
            robot.move(command, confidence)
            listening = False
        except queue.Empty:
            listening = True

        draw_grid(screen, robot)
        draw_status(screen, font_large, font_small, robot, listening)
        pygame.display.flip()
        clock.tick(30)


if __name__ == "__main__":
    main()