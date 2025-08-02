#!/usr/bin/env python3

import os
import json
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import joblib
import logging
from typing import Dict, Optional, Tuple
from scipy import stats
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('audio_processing.log')
    ]
)
logger = logging.getLogger(__name__)

class AudioProcessor:
    """
    Class for processing audio files and making predictions using ML models.
    Supports both Logistic Regression and Random Forest models.
    """
    
    def __init__(self, model_type: str = 'lr', model_dir: str = 'models', 
                 scaler_dir: str = 'data/extracted_features/scalers'):
        """
        Initialize the AudioProcessor.
        
        Args:
            model_type (str): Type of model to use ('lr' for Logistic Regression or 'rf' for Random Forest)
            model_dir (str): Directory containing the model files
            scaler_dir (str): Directory containing the scaler files
        """
        self.model_type = model_type.lower()
        if self.model_type not in ['lr', 'rf']:
            raise ValueError("model_type must be either 'lr' or 'rf'")
            
        self.model_dir = model_dir
        self.scaler_dir = scaler_dir
        
        # Set model path based on type
        self.model_path = os.path.join(
            model_dir,
            'audio_rf_model.joblib' if self.model_type == 'rf' else 'audio_lr_model.joblib'
        )
        
        # Initialize components
        self.model = None
        self.scaler = None
        self.feature_order = None
        
        # Load components
        self.load_model()
        self.load_scaler()
        self.load_feature_order()
        
        self.sr = 22050  # Sample rate for audio processing
    
    def load_model(self):
        """Load the ML model based on model_type."""
        try:
            self.model = joblib.load(self.model_path)
            logging.info(f"Loaded {self.model_type.upper()} model from {self.model_path}")
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            raise
    
    def load_scaler(self):
        """Load the StandardScaler."""
        try:
            scaler_path = os.path.join(self.scaler_dir, 'standard_scaler.joblib')
            self.scaler = joblib.load(scaler_path)
            logging.info(f"Loaded scaler from {scaler_path}")
        except Exception as e:
            logging.error(f"Error loading scaler: {str(e)}")
            raise
    
    def load_feature_order(self):
        """Load the feature order from JSON file."""
        try:
            feature_order_path = os.path.join(self.model_dir, 'feature_order.json')
            with open(feature_order_path, 'r') as f:
                self.feature_order = json.load(f)
            logging.info(f"Loaded feature order from {feature_order_path}")
        except Exception as e:
            logging.error(f"Error loading feature order: {str(e)}")
            raise
    
    def extract_features(self, audio_path: str) -> Optional[Dict[str, float]]:
        """
        Extract audio features from a WAV file.
        
        Args:
            audio_path (str): Path to the WAV file
            
        Returns:
            Optional[Dict[str, float]]: Dictionary of extracted features or None if extraction fails
        """
        try:
            # Load audio file
            y, sr = librosa.load(audio_path, sr=self.sr)
            
            # Initialize features dictionary
            features = {}
            
            # 1. MFCCs and their derivatives (20 coefficients × 4 stats × 3 types = 240 features)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            delta_mfccs = librosa.feature.delta(mfccs)
            delta2_mfccs = librosa.feature.delta(mfccs, order=2)
            
            # Process regular MFCCs
            for i in range(20):
                features[f'mfcc_{i+1}_mean'] = float(np.mean(mfccs[i]))
                features[f'mfcc_{i+1}_std'] = float(np.std(mfccs[i]))
                features[f'mfcc_{i+1}_skew'] = float(stats.skew(mfccs[i]))
                features[f'mfcc_{i+1}_kurt'] = float(stats.kurtosis(mfccs[i]))
            
            # Process delta MFCCs
            for i in range(20):
                features[f'delta_mfcc_{i+1}_mean'] = float(np.mean(delta_mfccs[i]))
                features[f'delta_mfcc_{i+1}_std'] = float(np.std(delta_mfccs[i]))
                features[f'delta_mfcc_{i+1}_skew'] = float(stats.skew(delta_mfccs[i]))
                features[f'delta_mfcc_{i+1}_kurt'] = float(stats.kurtosis(delta_mfccs[i]))
            
            # Process delta-delta MFCCs
            for i in range(20):
                features[f'delta2_mfcc_{i+1}_mean'] = float(np.mean(delta2_mfccs[i]))
                features[f'delta2_mfcc_{i+1}_std'] = float(np.std(delta2_mfccs[i]))
                features[f'delta2_mfcc_{i+1}_skew'] = float(stats.skew(delta2_mfccs[i]))
                features[f'delta2_mfcc_{i+1}_kurt'] = float(stats.kurtosis(delta2_mfccs[i]))
            
            # 2. Chroma STFT - mean + std (24 features)
            chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
            for i in range(12):
                features[f'chroma_{i+1}_mean'] = float(np.mean(chroma_stft[i]))
                features[f'chroma_{i+1}_std'] = float(np.std(chroma_stft[i]))
            
            # 3. Spectral features
            # Centroid
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            features['spectral_centroid_mean'] = float(np.mean(spectral_centroid))
            features['spectral_centroid_std'] = float(np.std(spectral_centroid))
            
            # Rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            features['spectral_rolloff_mean'] = float(np.mean(spectral_rolloff))
            features['spectral_rolloff_std'] = float(np.std(spectral_rolloff))
            
            # Bandwidth
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
            features['spectral_bandwidth_mean'] = float(np.mean(spectral_bandwidth))
            features['spectral_bandwidth_std'] = float(np.std(spectral_bandwidth))
            
            # Contrast
            spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            for i in range(7):
                features[f'spectral_contrast_{i+1}_mean'] = float(np.mean(spectral_contrast[i]))
                features[f'spectral_contrast_{i+1}_std'] = float(np.std(spectral_contrast[i]))
            
            # Flatness
            flatness = librosa.feature.spectral_flatness(y=y)
            features['spectral_flatness_mean'] = float(np.mean(flatness))
            features['spectral_flatness_std'] = float(np.std(flatness))
            
            # 4. Zero crossing rate
            zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
            features['zero_crossing_rate_mean'] = float(np.mean(zero_crossing_rate))
            features['zero_crossing_rate_std'] = float(np.std(zero_crossing_rate))
            
            # 5. RMS energy
            rms = librosa.feature.rms(y=y)
            features['rms_mean'] = float(np.mean(rms))
            features['rms_std'] = float(np.std(rms))
            features['rms_skew'] = float(stats.skew(rms[0]))
            features['rms_kurt'] = float(stats.kurtosis(rms[0]))
            
            # 6. Pitch (using YIN)
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_mean = np.mean(pitches[magnitudes > np.median(magnitudes)])
            features['pitch_mean'] = float(pitch_mean)
            features['pitch_std'] = float(np.std(pitches[magnitudes > np.median(magnitudes)]))
            
            # 7. Tempo
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            features['tempo'] = float(tempo)
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting features from {audio_path}: {str(e)}")
            return None
    
    def process_audio(self, audio_path: str) -> Dict[str, float]:
        """
        Process an audio file and return prediction results.
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            Dict[str, float]: Dictionary containing confidence score and label
        """
        try:
            # Check if file exists
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            
            # Extract features
            features = self.extract_features(audio_path)
            if features is None:
                raise ValueError("Feature extraction failed")
            
            # Ensure all required features are present
            for feature in self.feature_order:
                if feature not in features:
                    raise ValueError(f"Missing feature: {feature}")
            
            # Create ordered feature array
            ordered_features = np.array([features[f] for f in self.feature_order])
            
            # Normalize features
            features_scaled = self.scaler.transform(ordered_features.reshape(1, -1))
            
            # Get prediction probabilities
            proba = self.model.predict_proba(features_scaled)[0]
            confidence = proba[1]  # Probability of being real
            
            # Determine label
            label = "real" if confidence > 0.5 else "fake"
            
            return {
                "confidence_score": float(confidence),
                "label": label,
                "model_type": self.model_type
            }
            
        except Exception as e:
            logger.error(f"Error processing audio file {audio_path}: {str(e)}")
            raise

def process_audio_ml(audio_path: str) -> Dict[str, float]:
    """
    Process an audio file and return prediction results.
    
    Args:
        audio_path (str): Path to the audio file
        
    Returns:
        Dict[str, float]: Dictionary containing confidence score and label
    """
    try:
        processor = AudioProcessor()
        return processor.process_audio(audio_path)
    except Exception as e:
        logger.error(f"Error in process_audio_ml: {str(e)}")
        raise

if __name__ == "__main__":
    # Example usage
    try:
        result = process_audio_ml("path/to/your/audio.wav")
        print(f"Prediction: {result['label']} (confidence: {result['confidence_score']:.3f})")
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}") 