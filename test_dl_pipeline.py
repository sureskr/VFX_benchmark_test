import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import load_model
import logging

# ---------------------- CONFIG ---------------------- #
TEST_DIR = "test"
MODEL_PATH = "models/audio_dl_model.h5"
SAMPLE_RATE = 16000
DURATION = 30  # in seconds
N_MELS = 128
HOP_LENGTH = 512

# ---------------------------------------------------- #
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def preprocess_audio(file_path):
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
    log_mel = librosa.power_to_db(mel)
    log_mel = log_mel.astype(np.float32)
    log_mel = np.expand_dims(log_mel, axis=-1)  # (128, T, 1)
    return log_mel

def predict_class(model, input_tensor):
    input_tensor = np.expand_dims(input_tensor, axis=0)  # (1, 128, T, 1)
    pred = model.predict(input_tensor, verbose=0)[0][0]
    label = "real" if pred >= 0.5 else "fake"
    confidence = pred if label == "real" else 1 - pred
    return label, confidence

def infer():
    logging.info("Loading model...")
    model = load_model(MODEL_PATH)

    files = [f for f in os.listdir(TEST_DIR) if f.endswith(".wav")]
    logging.info(f"Found {len(files)} .wav files in {TEST_DIR}\n")

    for file in files:
        path = os.path.join(TEST_DIR, file)
        log_mel = preprocess_audio(path)
        label, confidence = predict_class(model, log_mel)
        logging.info(f"File: {file}")
        logging.info(f"Predicted: {label}  | Confidence: {confidence:.4f}")
        logging.info("")

if __name__ == "__main__":
    infer() 