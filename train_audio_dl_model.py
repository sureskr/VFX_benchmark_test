#!/usr/bin/env python3

import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import logging
from pathlib import Path
from typing import Tuple, List
import argparse
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('dl_model_training.log')
    ]
)
logger = logging.getLogger(__name__)

class AudioDataGenerator:
    """
    Class for loading and preprocessing audio data for deep learning.
    """
    def __init__(self, sr: int = 16000, n_mels: int = 128, duration: int = 30):
        """
        Initialize the data generator.
        
        Args:
            sr (int): Sample rate
            n_mels (int): Number of mel bands
            duration (int): Duration in seconds
        """
        self.sr = sr
        self.n_mels = n_mels
        self.duration = duration
        self.n_fft = 2048
        self.hop_length = 512
        
        # Calculate number of time steps
        self.n_frames = int((self.sr * self.duration) / self.hop_length) + 1
        
    def load_and_preprocess(self, file_path: str) -> np.ndarray:
        """
        Load and preprocess a single audio file.
        
        Args:
            file_path (str): Path to the audio file
            
        Returns:
            np.ndarray: Preprocessed mel spectrogram
        """
        try:
            # Load audio file
            y, sr = librosa.load(file_path, sr=self.sr, mono=True)
            
            # Extract mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=y,
                sr=self.sr,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length
            )
            
            # Convert to log scale
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Normalize
            mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min())
            
            # Ensure fixed size
            if mel_spec_norm.shape[1] > self.n_frames:
                mel_spec_norm = mel_spec_norm[:, :self.n_frames]
            else:
                # Pad with zeros if shorter
                pad_width = self.n_frames - mel_spec_norm.shape[1]
                mel_spec_norm = np.pad(mel_spec_norm, ((0, 0), (0, pad_width)))
            
            return mel_spec_norm
            
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {str(e)}")
            return None
    
    def load_dataset(self, real_dir: str, fake_dir: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and preprocess all audio files from both directories.
        
        Args:
            real_dir (str): Directory containing real audio files
            fake_dir (str): Directory containing fake audio files
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Features and labels
        """
        X = []
        y = []
        
        # Process real files
        real_files = list(Path(real_dir).glob("*.wav"))
        logger.info(f"Found {len(real_files)} real audio files")
        
        for file_path in real_files:
            features = self.load_and_preprocess(str(file_path))
            if features is not None:
                X.append(features)
                y.append(1)  # Real label
        
        # Process fake files
        fake_files = list(Path(fake_dir).glob("*.wav"))
        logger.info(f"Found {len(fake_files)} fake audio files")
        
        for file_path in fake_files:
            features = self.load_and_preprocess(str(file_path))
            if features is not None:
                X.append(features)
                y.append(0)  # Fake label
        
        # Convert to numpy arrays
        X = np.array(X)
        y = np.array(y)
        
        # Add channel dimension
        X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
        
        logger.info(f"Dataset shape: {X.shape}")
        logger.info(f"Labels shape: {y.shape}")
        
        return X, y

def create_model(input_shape: Tuple[int, int, int]) -> models.Model:
    """
    Create the CNN model architecture.
    
    Args:
        input_shape (Tuple[int, int, int]): Input shape (height, width, channels)
        
    Returns:
        models.Model: Compiled Keras model
    """
    model = models.Sequential([
        # First Conv block
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Second Conv block
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Third Conv block
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),  # Added dropout after last MaxPooling
        
        # Global pooling and classification
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    
    # Compile model
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC()]
    )
    
    return model

def plot_training_history(history: tf.keras.callbacks.History, save_path: str):
    """
    Plot training history and save to file.
    
    Args:
        history (tf.keras.callbacks.History): Training history
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(12, 4))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main():
    """Main function to train the model."""
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('models/plots', exist_ok=True)
    
    # Initialize data generator
    data_gen = AudioDataGenerator()
    
    # Load dataset
    logger.info("Loading and preprocessing dataset...")
    X, y = data_gen.load_dataset(
        real_dir='data/audio/real',
        fake_dir='data/audio/fake'
    )
    
    # Create and compile model
    logger.info("Creating model...")
    model = create_model(input_shape=(128, data_gen.n_frames, 1))
    model.summary()
    
    # Define callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            patience=3,
            factor=0.5,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            'models/audio_dl_model.h5',
            monitor='val_loss',
            save_best_only=True
        )
    ]
    
    # Perform stratified train-test split
    logger.info("Performing stratified train-test split...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, 
        test_size=0.2, 
        stratify=y, 
        random_state=42
    )
    
    logger.info(f"Training set shape: {X_train.shape}")
    logger.info(f"Validation set shape: {X_val.shape}")
    logger.info(f"Training set class distribution: {np.bincount(y_train)}")
    logger.info(f"Validation set class distribution: {np.bincount(y_val)}")
    
    # Train model
    logger.info("Training model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=8,
        callbacks=callbacks,
        verbose=1
    )
    
    # Plot training history
    plot_training_history(
        history,
        'models/plots/audio_dl_training.png'
    )
    
    # Print final metrics
    logger.info("\nFinal Metrics:")
    logger.info(f"Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    logger.info(f"Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
    logger.info(f"Training AUC: {history.history['auc'][-1]:.4f}")
    logger.info(f"Validation AUC: {history.history['val_auc'][-1]:.4f}")

if __name__ == "__main__":
    main() 