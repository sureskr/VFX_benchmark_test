#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from scipy import stats
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class AudioFeatureExtractor:
    """
    Class for extracting and processing audio features from WAV files.
    """
    def __init__(self, sr: int = 22050):
        """
        Initialize the feature extractor.
        
        Args:
            sr (int): Sample rate for audio processing
        """
        self.sr = sr
        self.scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler()
        
    def extract_features(self, audio_path: str) -> Optional[Dict[str, float]]:
        """
        Extract comprehensive audio features from a WAV file.
        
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
                features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
                features[f'mfcc_{i+1}_std'] = np.std(mfccs[i])
                features[f'mfcc_{i+1}_skew'] = stats.skew(mfccs[i])
                features[f'mfcc_{i+1}_kurt'] = stats.kurtosis(mfccs[i])
            
            # Process delta MFCCs
            for i in range(20):
                features[f'delta_mfcc_{i+1}_mean'] = np.mean(delta_mfccs[i])
                features[f'delta_mfcc_{i+1}_std'] = np.std(delta_mfccs[i])
                features[f'delta_mfcc_{i+1}_skew'] = stats.skew(delta_mfccs[i])
                features[f'delta_mfcc_{i+1}_kurt'] = stats.kurtosis(delta_mfccs[i])
            
            # Process delta-delta MFCCs
            for i in range(20):
                features[f'delta2_mfcc_{i+1}_mean'] = np.mean(delta2_mfccs[i])
                features[f'delta2_mfcc_{i+1}_std'] = np.std(delta2_mfccs[i])
                features[f'delta2_mfcc_{i+1}_skew'] = stats.skew(delta2_mfccs[i])
                features[f'delta2_mfcc_{i+1}_kurt'] = stats.kurtosis(delta2_mfccs[i])
            
            # 2. Chroma STFT - mean + std (24 features)
            chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
            for i in range(12):
                features[f'chroma_{i+1}_mean'] = np.mean(chroma_stft[i])
                features[f'chroma_{i+1}_std'] = np.std(chroma_stft[i])
            
            # 3. Spectral features
            # Centroid
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            features['spectral_centroid_mean'] = np.mean(spectral_centroid)
            features['spectral_centroid_std'] = np.std(spectral_centroid)
            
            # Rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
            features['spectral_rolloff_std'] = np.std(spectral_rolloff)
            
            # Bandwidth
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
            features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
            features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)
            
            # Contrast
            spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            for i in range(7):
                features[f'spectral_contrast_{i+1}_mean'] = np.mean(spectral_contrast[i])
                features[f'spectral_contrast_{i+1}_std'] = np.std(spectral_contrast[i])
            
            # Flatness
            flatness = librosa.feature.spectral_flatness(y=y)
            features['spectral_flatness_mean'] = np.mean(flatness)
            features['spectral_flatness_std'] = np.std(flatness)
            
            # 4. Zero crossing rate
            zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
            features['zero_crossing_rate_mean'] = np.mean(zero_crossing_rate)
            features['zero_crossing_rate_std'] = np.std(zero_crossing_rate)
            
            # 5. RMS energy
            rms = librosa.feature.rms(y=y)
            features['rms_mean'] = np.mean(rms)
            features['rms_std'] = np.std(rms)
            features['rms_skew'] = stats.skew(rms[0])
            features['rms_kurt'] = stats.kurtosis(rms[0])
            
            # 6. Pitch (using YIN)
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_mean = np.mean(pitches[magnitudes > np.median(magnitudes)])
            features['pitch_mean'] = pitch_mean
            features['pitch_std'] = np.std(pitches[magnitudes > np.median(magnitudes)])
            
            # 7. Tempo
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            features['tempo'] = tempo
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting features from {audio_path}: {str(e)}")
            return None

    def normalize_features(self, df: pd.DataFrame, save_scalers: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Normalize features using StandardScaler and MinMaxScaler.
        
        Args:
            df (pd.DataFrame): DataFrame containing features
            save_scalers (bool): Whether to save scaler objects
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Standardized and min-max scaled DataFrames
        """
        # Separate features and metadata
        feature_cols = [col for col in df.columns if col not in ['filename', 'label']]
        metadata = df[['filename', 'label']]
        features = df[feature_cols]
        
        # Standard scaling
        standardized = pd.DataFrame(
            self.scaler.fit_transform(features),
            columns=feature_cols,
            index=df.index
        )
        standardized = pd.concat([metadata, standardized], axis=1)
        
        # Min-max scaling
        minmax_scaled = pd.DataFrame(
            self.minmax_scaler.fit_transform(features),
            columns=feature_cols,
            index=df.index
        )
        minmax_scaled = pd.concat([metadata, minmax_scaled], axis=1)
        
        # Save scalers if requested
        if save_scalers:
            import joblib
            os.makedirs('data/extracted_features/scalers', exist_ok=True)
            joblib.dump(self.scaler, 'data/extracted_features/scalers/standard_scaler.joblib')
            joblib.dump(self.minmax_scaler, 'data/extracted_features/scalers/minmax_scaler.joblib')
        
        return standardized, minmax_scaled

def process_audio_directory(directory_path: str, label: int, extractor: AudioFeatureExtractor) -> List[Dict]:
    """
    Process all WAV files in a directory and extract features.
    
    Args:
        directory_path (str): Path to directory containing WAV files
        label (int): Label for the audio files (1 for real, 0 for fake)
        extractor (AudioFeatureExtractor): Feature extractor instance
        
    Returns:
        List[Dict]: List of dictionaries containing features and metadata
    """
    features_list = []
    skipped_files = []
    
    try:
        # Ensure directory exists
        if not os.path.exists(directory_path):
            logger.error(f"Directory not found: {directory_path}")
            return features_list
        
        # Get list of WAV files
        wav_files = list(Path(directory_path).glob('*.wav'))
        
        # Process each WAV file with progress bar
        for file_path in tqdm(wav_files, desc=f"Processing {os.path.basename(directory_path)}"):
            # Extract features
            features = extractor.extract_features(str(file_path))
            if features:
                # Add metadata
                features['filename'] = file_path.name
                features['label'] = label
                features_list.append(features)
            else:
                skipped_files.append(file_path.name)
                
    except Exception as e:
        logger.error(f"Error processing directory {directory_path}: {str(e)}")
    
    # Log skipped files
    if skipped_files:
        logger.warning(f"Skipped {len(skipped_files)} files in {directory_path}:")
        for file in skipped_files:
            logger.warning(f"  - {file}")
    
    return features_list

def main():
    """
    Main function to process audio files and save features to CSV.
    """
    # Initialize feature extractor
    extractor = AudioFeatureExtractor()
    
    # Define directories and labels
    directories = [
        ('data/audio/real/', 1),
        ('data/audio/fake/', 0)
    ]
    
    # Create output directory
    output_dir = 'data/extracted_features'
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each directory
    all_features = []
    for directory, label in directories:
        logger.info(f"Processing directory: {directory}")
        features = process_audio_directory(directory, label, extractor)
        all_features.extend(features)
    
    # Convert to DataFrame and save
    if all_features:
        # Create DataFrame
        df = pd.DataFrame(all_features)
        
        # Log feature statistics
        logger.info(f"Total features extracted: {len(df.columns) - 2}")  # -2 for filename and label
        logger.info(f"Total samples processed: {len(df)}")
        logger.info(f"Samples per class:")
        logger.info(f"  - Real (1): {len(df[df['label'] == 1])}")
        logger.info(f"  - Fake (0): {len(df[df['label'] == 0])}")
        
        # Save raw features
        output_path = os.path.join(output_dir, 'audio_features.csv')
        df.to_csv(output_path, index=False)
        logger.info(f"Raw features saved to {output_path}")
        
        # Normalize features
        standardized_df, minmax_df = extractor.normalize_features(df)
        
        # Save normalized features
        standardized_path = os.path.join(output_dir, 'audio_features_standardized.csv')
        minmax_path = os.path.join(output_dir, 'audio_features_minmax.csv')
        
        standardized_df.to_csv(standardized_path, index=False)
        minmax_df.to_csv(minmax_path, index=False)
        
        logger.info(f"Standardized features saved to {standardized_path}")
        logger.info(f"Min-max scaled features saved to {minmax_path}")
    else:
        logger.warning("No features were extracted from any files")

if __name__ == "__main__":
    main() 