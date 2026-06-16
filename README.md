# Speech-Based Robot Navigation Using Real-Time Command Classification

A voice-controlled robot navigation system where spoken commands are classified in real time using a deep learning pipeline and used to drive a simulated robot across a 2D grid environment. Built for the Machine Learning for Robotics course.

---

## Demo

Speak one of six navigation commands into your microphone. The system detects your voice, classifies the command, and moves the robot on screen — live.

| Command | Action |
|---------|--------|
| `forward` | Move robot up |
| `backward` | Move robot down |
| `left` | Move robot left |
| `right` | Move robot right |
| `stop` | Freeze robot |
| `go` | Reset robot to start |

---

## How It Works

```
Microphone → PyAudio (30ms frames) → WebRTC VAD (speech detection)
    → Audio segment → YAMNet (1024-dim embeddings)
    → Dense Classifier (82% accuracy) → Command label
    → Pygame robot grid → Robot moves
```

### Pipeline Breakdown

**1. Voice Activity Detection**
The microphone continuously listens using PyAudio. Each 30ms audio frame is passed to WebRTC VAD (mode 3 — maximum noise filtering) to detect whether speech is present. Recording begins on speech detection and stops after 20 consecutive silent frames (~600ms). A minimum of 10 speech frames must be detected to trigger classification — preventing noise bursts from moving the robot.

**2. Feature Extraction — YAMNet**
Google's YAMNet model (pretrained on 2M+ AudioSet clips) converts raw audio into a 1024-dimensional embedding vector capturing rich acoustic features. Each audio segment is padded/trimmed to exactly 1 second at 16kHz before extraction. Embeddings are averaged across time frames to produce a single fixed-size feature vector per clip.

**3. Command Classification**
A small dense neural network trained on top of YAMNet embeddings classifies the audio into one of 6 commands. The model outputs a softmax probability distribution — predictions below 55% confidence are discarded to prevent false triggers from background noise.

**4. Robot Simulation**
A 15×15 Pygame grid renders the robot's navigation in real time. The robot respects obstacle and boundary constraints. A blue trail tracks the robot's path history up to 40 steps. The status bar displays the detected command, confidence level, and microphone status.

---

## Project Structure

```
ML project/
├── create_embeddings.py      # Extract YAMNet embeddings from dataset
├── train_model.py            # Train dense classifier on embeddings
├── robot_grid.py             # Standalone robot grid (keyboard control)
├── demo.py                   # Full live demo (voice → robot)
├── X_embeddings.npy          # Saved YAMNet embeddings
├── y_labels.npy              # Saved labels
├── voice_command_model.keras # Trained Keras classifier
├── label_map.json            # Integer → command label mapping
└── ml_env/                   # Python 3.11 virtual environment
```

---

## Dataset

**Google Speech Commands Dataset v2**
- Source: [research.google.com/audioset](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz)
- 11,221 one-second `.wav` recordings across 6 command classes
- Recorded by thousands of speakers under varied conditions

| Command | Samples |
|---------|---------|
| left | 2,000 |
| right | 2,000 |
| stop | 2,000 |
| go | 2,000 |
| backward | 1,664 |
| forward | 1,557 |
| **Total** | **11,221** |

---

## Model

| Component | Details |
|-----------|---------|
| Feature Extractor | YAMNet (pretrained, frozen) |
| Embedding Size | 1024 dimensions |
| Classifier | Dense Neural Network (Keras) |
| Architecture | Input(1024) → Dense(256, ReLU) → Dropout(0.3) → Dense(128, ReLU) → Dense(6, Softmax) |
| Optimizer | Adam |
| Loss | Sparse Categorical Cross-Entropy |
| Epochs | 30 |
| Test Accuracy | **82%** |
| Confidence Threshold | 55% (predictions below this are ignored) |

---

## Requirements

- Python 3.11
- Microphone

### Installation

**Step 1 — Create virtual environment with Python 3.11**
```bash
py -3.11 -m venv ml_env
ml_env\Scripts\activate
```

**Step 2 — Install dependencies**
```bash
pip install tensorflow tensorflow-hub keras librosa numpy pyaudio webrtcvad pygame scikit-learn seaborn joblib tqdm
```

---

## Usage

### Step 1 — Extract YAMNet embeddings from dataset
```bash
python create_embeddings.py
```
> Update `DATA_DIR` in the script to your dataset path. This saves `X_embeddings.npy` and `y_labels.npy`. Takes 10–20 minutes on CPU.

### Step 2 — Train the classifier
```bash
python train_model.py
```
> Trains the dense network on saved embeddings. Saves `voice_command_model.keras` and `label_map.json`. Takes under a minute.

### Step 3 — (Optional) Test the robot grid with keyboard
```bash
python robot_grid.py
```
> Use `W/A/S/D` or arrow keys to move, `Space` to stop, `R` to reset.

### Step 4 — Run the full voice demo
```bash
python demo.py
```
> Loads models, opens the grid, and starts listening. Speak a command and watch the robot move.

---

## Tuning

If the robot is too sensitive to background noise or not responding to your voice, adjust these values in `demo.py`:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `VAD_MODE` | `3` | VAD aggressiveness (0–3). Higher = less sensitive to noise |
| `CONFIDENCE` | `0.55` | Minimum prediction confidence (0–1). Raise to reduce false triggers |
| `SILENCE_LIMIT` | `20` | Frames of silence before cutting off (~600ms). Raise if commands get cut off |
| `MIN_SPEECH` | `10` | Minimum speech frames to trigger classification. Raise to ignore short sounds |

---

## Course

Machine Learning for Robotics
