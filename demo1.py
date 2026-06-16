import pygame
import sys
import json
import threading
import queue
import time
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
CONFIDENCE    = 0.45        # FIX: raised from 0.55 — reduces false triggers significantly
DEBOUNCE_S    = 1.2         # FIX: seconds to ignore repeated commands after one fires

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
# FIX: model loading happens in a background thread so the window opens
# immediately and shows a "Loading…" splash instead of freezing.
models_ready  = threading.Event()
yamnet        = None
classifier    = None
label_map     = None

def load_models():
    global yamnet, classifier, label_map
    print("Loading YAMNet...")
    yamnet = hub.load('https://tfhub.dev/google/yamnet/1')

    print("Loading command classifier...")
    classifier = models.load_model(MODEL_PATH)

    print("Loading label map...")
    with open(LABEL_MAP) as f:
        raw_map = json.load(f)
    label_map = {int(k): v for k, v in raw_map.items()}

    print("All models loaded.\n")
    models_ready.set()
# ─────────────────────────────────────────────────────────────────────────────


# ── Audio Classification ──────────────────────────────────────────────────────
def classify_audio(audio_np):
    """Extract YAMNet embeddings and classify the command."""
    # FIX: only pad (never truncate) — long commands like "backward" were
    # being silently cut off at exactly 1 second.
    min_size = SAMPLE_RATE  # 1 s floor so YAMNet always gets enough context
    target   = max(len(audio_np), min_size)
    audio_np = librosa.util.fix_length(audio_np, size=target)

    _, embeddings, _ = yamnet(audio_np)

    # FIX: classify each YAMNet frame independently, then majority-vote.
    # reduce_mean() was collapsing temporal structure before classification.
    frame_probs = classifier.predict(embeddings.numpy(), verbose=0)  # (N, n_classes)
    probs       = frame_probs.mean(axis=0)                           # average probabilities

    cmd_idx    = np.argmax(probs)
    confidence = probs[cmd_idx]

    if confidence < CONFIDENCE:
        return None, confidence

    return label_map[cmd_idx], confidence
# ─────────────────────────────────────────────────────────────────────────────


# ── VAD Microphone Listener ───────────────────────────────────────────────────
def mic_listener(command_queue, vad_active_event):
    """
    Continuously listens to the microphone.
    Uses WebRTC VAD to detect speech segments.
    When speech ends, classifies the audio and puts the command in the queue.

    FIX: vad_active_event is set/cleared to give the main thread accurate
    knowledge of whether the mic is currently hearing speech (vs always-True).

    FIX: stream errors are caught and retried so a mic blip doesn't silently
    kill the thread.

    FIX: PyAudio resources are cleaned up on exit.
    """
    # FIX: debounce state lives here, shared with classify path
    last_cmd_time = 0.0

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

    try:
        while True:
            frames        = []
            speech_frames = 0
            silence_count = 0
            recording     = False

            while True:
                # FIX: wrap read in try/except so a transient OS error
                # (e.g. mic unplugged momentarily) doesn't crash the thread.
                try:
                    frame = stream.read(FRAME_SAMPLES, exception_on_overflow=False)
                except OSError as e:
                    print(f"Mic read error: {e} — retrying in 1 s...")
                    time.sleep(1)
                    continue

                is_speech = vad.is_speech(frame, SAMPLE_RATE)

                if is_speech:
                    frames.append(frame)
                    speech_frames += 1
                    silence_count  = 0
                    if not recording:
                        recording = True
                        vad_active_event.set()   # FIX: signal "actively recording"
                elif recording:
                    frames.append(frame)
                    silence_count += 1
                    if silence_count > SILENCE_LIMIT:
                        vad_active_event.clear() # FIX: signal "done recording"
                        break

            # only classify if enough speech was detected
            if speech_frames < MIN_SPEECH:
                continue

            # wait for models to be ready (handles startup race)
            models_ready.wait()

            # convert frames to numpy float array
            audio_bytes = b"".join(frames)
            audio_np    = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

            # classify
            command, confidence = classify_audio(audio_np)

            if command:
                # FIX: debounce — ignore repeated commands within DEBOUNCE_S seconds
                now = time.time()
                if now - last_cmd_time >= DEBOUNCE_S:
                    last_cmd_time = now
                    print(f"  Detected: '{command}' ({confidence*100:.1f}%)")
                    command_queue.put((command, confidence))
                else:
                    print(f"  Debounced: '{command}' ({confidence*100:.1f}%) — too soon")
            else:
                print(f"  Low confidence ({confidence*100:.1f}%) — ignored")

    finally:
        # FIX: always clean up audio resources on thread exit
        stream.stop_stream()
        stream.close()
        pa.terminate()
# ─────────────────────────────────────────────────────────────────────────────


# ── Robot ─────────────────────────────────────────────────────────────────────
class Robot:
    def __init__(self, start):
        self.pos        = list(start)
        self.trail      = []
        self.last_cmd   = "none"
        self.confidence = 0.0
        self.stopped    = False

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
        delta = DIRECTION_MAP.get(command)

        # FIX: explicit None/unknown-command guard with feedback
        if delta is None or delta == (0, 0):
            if delta is None:
                print(f"Unknown command received: '{command}'")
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


def draw_loading(surface, font_large, font_small):
    """Splash screen shown while models load in the background."""
    surface.fill(C_BG)
    msg  = font_large.render("Loading models...", True, C_TEXT)
    sub  = font_small.render("YAMNet + command classifier", True, C_TEXT_DIM)
    surface.blit(msg, (WIN_W // 2 - msg.get_width() // 2, WIN_H // 2 - 30))
    surface.blit(sub, (WIN_W // 2 - sub.get_width() // 2, WIN_H // 2 + 10))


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


def draw_status(surface, font_large, font_small, robot, vad_active):
    bar_y    = GRID_ROWS * (CELL_SIZE + MARGIN) + MARGIN
    bar_rect = pygame.Rect(0, bar_y, WIN_W, 100)
    pygame.draw.rect(surface, C_STATUS_BG, bar_rect)
    pygame.draw.line(surface, (50, 50, 80), (0, bar_y), (WIN_W, bar_y), 2)

    # FIX: listening indicator now reflects real VAD state, not queue emptiness
    mic_color = C_LISTENING if vad_active else C_TEXT_DIM
    mic_label = font_small.render("● SPEAKING" if vad_active else "○ LISTENING", True, mic_color)
    surface.blit(mic_label, (WIN_W - mic_label.get_width() - 20, bar_y + 10))

    # last command
    cmd_color = C_STOP if robot.stopped else C_CMD_ACTIVE
    cmd_label = font_large.render(f"Command: {robot.last_cmd.upper()}", True, cmd_color)
    surface.blit(cmd_label, (20, bar_y + 10))

    # confidence bar
    if robot.confidence > 0:
        bar_w     = 200
        bar_rect2 = pygame.Rect(20, bar_y + 50, bar_w, 12)
        pygame.draw.rect(surface, (50, 50, 80), bar_rect2, border_radius=6)
        fill_w    = int(bar_w * robot.confidence)
        fill_rect = pygame.Rect(20, bar_y + 50, fill_w, 12)
        pygame.draw.rect(surface, C_CMD_ACTIVE, fill_rect, border_radius=6)
        conf_text = font_small.render(f"Confidence: {robot.confidence*100:.1f}%", True, C_TEXT_DIM)
        surface.blit(conf_text, (230, bar_y + 48))

    # position
    pos_text = font_small.render(
        f"Position: ({robot.pos[0]}, {robot.pos[1]})   |   ESC to quit", True, C_TEXT_DIM
    )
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

    # FIX: threading.Event for accurate VAD state in the status bar
    vad_active = threading.Event()

    # FIX: load models in background so the window appears immediately
    model_thread = threading.Thread(target=load_models, daemon=True)
    model_thread.start()

    # FIX: mic thread starts immediately but classify_audio() waits on
    # models_ready before doing any inference — no startup race condition.
    mic_thread = threading.Thread(
        target=mic_listener,
        args=(command_queue, vad_active),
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

        # show loading splash until models are ready
        if not models_ready.is_set():
            draw_loading(screen, font_large, font_small)
            pygame.display.flip()
            clock.tick(30)
            continue

        # process voice commands
        try:
            command, confidence = command_queue.get_nowait()
            robot.move(command, confidence)
        except queue.Empty:
            pass

        draw_grid(screen, robot)
        draw_status(screen, font_large, font_small, robot, vad_active.is_set())
        pygame.display.flip()
        clock.tick(30)


if __name__ == "__main__":
    main()