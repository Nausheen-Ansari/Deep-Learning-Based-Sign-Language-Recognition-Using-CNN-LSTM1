import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    TimeDistributed,
    Conv2D,
    MaxPooling2D,
    Flatten,
    LSTM,
    Dense,
    Dropout,
)
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# -----------------------------
# 1. Configuration Parameters
# -----------------------------
SEQUENCE_LENGTH = 20   # Number of frames per sign video
IMG_HEIGHT = 64        # Frame height
IMG_WIDTH = 64         # Frame width
CHANNELS = 3           # RGB channels
NUM_CLASSES = 5        # Number of sign language gestures (e.g., Hello, Thanks, Yes, No, Please)
BATCH_SIZE = 8
EPOCHS = 15

# -----------------------------
# 2. Build CNN-LSTM Model
# -----------------------------
def build_cnn_lstm_model(seq_len, height, width, channels, num_classes):
    model = Sequential([
        # Spatial Feature Extraction (CNN applied to each frame)
        TimeDistributed(
            Conv2D(32, (3, 3), activation="relu", padding="same"),
            input_shape=(seq_len, height, width, channels),
        ),
        TimeDistributed(MaxPooling2D((2, 2))),

        TimeDistributed(Conv2D(64, (3, 3), activation="relu", padding="same")),
        TimeDistributed(MaxPooling2D((2, 2))),

        TimeDistributed(Flatten()),

        # Temporal Feature Extraction (LSTM across the sequence of frames)
        LSTM(64, return_sequences=False),
        Dropout(0.5),

        # Classification Head
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# -----------------------------
# 3. Load / Generate Dataset
# -----------------------------
# Replace this block with your real video frame loader.
# Expected X shape: (num_samples, SEQUENCE_LENGTH, IMG_HEIGHT, IMG_WIDTH, CHANNELS)
# Expected y shape: (num_samples,)
num_samples = 100
X = np.random.rand(num_samples, SEQUENCE_LENGTH, IMG_HEIGHT, IMG_WIDTH, CHANNELS).astype("float32")
y = np.random.randint(0, NUM_CLASSES, size=(num_samples,))
y_categorical = to_categorical(y, num_classes=NUM_CLASSES)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Train & Save Model
# -----------------------------
if __name__ == "__main__":
    model = build_cnn_lstm_model(
        SEQUENCE_LENGTH, IMG_HEIGHT, IMG_WIDTH, CHANNELS, NUM_CLASSES
    )
    model.summary()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
    )

    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    model.save("sign_language_cnn_lstm.h5")
    print("Model saved to sign_language_cnn_lstm.h5")
