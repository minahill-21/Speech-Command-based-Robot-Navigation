from sklearn.model_selection import train_test_split
from keras import layers, models
import numpy as np
import json

COMMANDS = ['forward', 'backward', 'left', 'right', 'stop', 'go']

# Load your pre-extracted features
X = np.load('X_embeddings.npy')
y = np.load('y_labels.npy')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Build a simple dense network
model = models.Sequential([
    layers.Input(shape=(1024,)),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dense(6, activation='softmax') # 6 output classes
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])


model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Save the model
model.save("voice_command_model.keras")

# Save the label mapping

label_map = {i: cmd for i, cmd in enumerate(COMMANDS)}
with open("label_map.json", "w") as f:
    json.dump(label_map, f)
print("Label map saved as label_map.json")
