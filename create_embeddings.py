import os
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import librosa

# 1. Configuration
DATA_DIR = "C:/Users/Farooq/source/repos/ML project" # Path to your dataset
COMMANDS = ['forward', 'backward', 'left', 'right', 'stop', 'go']
SAMPLE_RATE = 16000

# 2. Load YAMNet (The Pre-trained feature extractor)
print("Loading YAMNet...")
yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')

def extract_yamnet_embeddings(file_path):
    # Load audio and ensure it is 16kHz mono
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    # Pad or trim to exactly 1 second (16000 samples)
    audio = librosa.util.fix_length(audio, size=SAMPLE_RATE)
    
    # Run YAMNet
    scores, embeddings, spectrogram = yamnet_model(audio)
    
    # Take the mean of embeddings over time to get a single vector per file
    return tf.reduce_mean(embeddings, axis=0).numpy()

# 3. Process the Dataset
X, y = [], []

for label, command in enumerate(COMMANDS):
    folder_path = os.path.join(DATA_DIR, command)
    print(f"Processing: {command}...")
    
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.wav'):
            try:
                emb = extract_yamnet_embeddings(os.path.join(folder_path, file_name))
                X.append(emb)
                y.append(label)
            except Exception as e:
                print(f"Skipping {file_name}: {e}")

X = np.array(X)
y = np.array(y)

# Save processed data so you don't have to run this again
np.save('X_embeddings.npy', X)
np.save('y_labels.npy', y)
print(f"Done! Saved {len(X)} samples.")
