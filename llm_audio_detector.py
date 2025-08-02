#!/usr/bin/env python3

import os
import json
import pandas as pd
import numpy as np
import logging
import time
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import openai
from prepare_audio_data import AudioFeatureExtractor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('llm_audio_detection.log')
    ]
)
logger = logging.getLogger(__name__)

class LLMAudioDetector:
    """
    LLM-based audio deepfake detection using extracted audio features.
    Integrates with existing AudioFeatureExtractor for feature extraction.
    """
    
    def __init__(self, api_key: str = None, model: str = "gpt-4"):
        """
        Initialize the LLM audio detector.
        
        Args:
            api_key (str): OpenAI API key (will try to get from environment if None)
            model (str): LLM model to use for analysis
        """
        self.model = model
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        openai.api_key = self.api_key
        
        # Initialize feature extractor
        self.feature_extractor = AudioFeatureExtractor()
        
        # Create necessary directories
        os.makedirs('llm_results', exist_ok=True)
        os.makedirs('llm_results/csv', exist_ok=True)
        os.makedirs('llm_results/analysis', exist_ok=True)
        
        logger.info(f"LLM Audio Detector initialized with model: {model}")
    
    def extract_and_save_features(self, audio_dir: str, label: str) -> str:
        """
        Extract features from audio files and save to CSV for LLM analysis.
        
        Args:
            audio_dir (str): Directory containing audio files
            label (str): Label for the audio files ('real' or 'fake')
            
        Returns:
            str: Path to the generated CSV file
        """
        logger.info(f"Extracting features from {audio_dir} (label: {label})")
        
        features_list = []
        skipped_files = []
        
        # Get all WAV files
        wav_files = [f for f in os.listdir(audio_dir) if f.lower().endswith('.wav')]
        logger.info(f"Found {len(wav_files)} WAV files")
        
        for filename in tqdm(wav_files, desc=f"Processing {label} files"):
            file_path = os.path.join(audio_dir, filename)
            
            # Extract features
            features = self.feature_extractor.extract_features(file_path)
            
            if features:
                features['filename'] = filename
                features['label'] = 1 if label == 'real' else 0
                features['label_text'] = label
                features_list.append(features)
            else:
                skipped_files.append(filename)
        
        if skipped_files:
            logger.warning(f"Skipped {len(skipped_files)} files due to extraction errors")
        
        # Create DataFrame
        df = pd.DataFrame(features_list)
        
        # Save to CSV
        csv_path = f'llm_results/csv/{label}_audio_features.csv'
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved {len(features_list)} feature vectors to {csv_path}")
        
        return csv_path
    
    def create_llm_prompt(self, features: Dict) -> str:
        """
        Create a structured prompt for LLM analysis.
        
        Args:
            features (Dict): Dictionary of audio features
            
        Returns:
            str: Formatted prompt for LLM
        """
        def to_scalar(val):
            # Convert numpy arrays or lists to float (mean), else return float
            if isinstance(val, (np.ndarray, list)):
                return float(np.mean(val))
            try:
                return float(val)
            except Exception:
                return 0.0

        # Select key features for LLM analysis (subset of most important ones)
        key_features = {
            'mfcc_1_mean': to_scalar(features.get('mfcc_1_mean', 0)),
            'mfcc_1_std': to_scalar(features.get('mfcc_1_std', 0)),
            'spectral_centroid_mean': to_scalar(features.get('spectral_centroid_mean', 0)),
            'spectral_rolloff_mean': to_scalar(features.get('spectral_rolloff_mean', 0)),
            'zero_crossing_rate_mean': to_scalar(features.get('zero_crossing_rate_mean', 0)),
            'rms_mean': to_scalar(features.get('rms_mean', 0)),
            'pitch_mean': to_scalar(features.get('pitch_mean', 0)),
            'tempo': to_scalar(features.get('tempo', 0)),
            'spectral_flatness_mean': to_scalar(features.get('spectral_flatness_mean', 0))
        }
        
        prompt = f"""
You are an expert audio forensics analyst specializing in deepfake detection. Your task is to analyze audio features and determine if the audio is from a real human voice or an AI-generated deepfake.

AUDIO FEATURES:
- MFCC 1 (Mean): {key_features['mfcc_1_mean']:.4f}
- MFCC 1 (Std): {key_features['mfcc_1_std']:.4f}
- Spectral Centroid (Mean): {key_features['spectral_centroid_mean']:.4f}
- Spectral Rolloff (Mean): {key_features['spectral_rolloff_mean']:.4f}
- Zero Crossing Rate (Mean): {key_features['zero_crossing_rate_mean']:.4f}
- RMS Energy (Mean): {key_features['rms_mean']:.4f}
- Pitch (Mean): {key_features['pitch_mean']:.4f}
- Tempo: {key_features['tempo']:.2f}
- Spectral Flatness (Mean): {key_features['spectral_flatness_mean']:.4f}

ANALYSIS FRAMEWORK:

REAL HUMAN SPEECH CHARACTERISTICS:
1. Natural variation in MFCC coefficients (std values typically 0.1-2.0)
2. Spectral centroid varies naturally (typical range 1000-4000 Hz)
3. Natural breathing patterns and pauses
4. Variable pitch contours with natural inflections
5. Spectral rolloff shows natural frequency distribution
6. Zero crossing rate varies with speech content (typical 0.01-0.1)
7. RMS energy shows natural amplitude variations
8. Tempo varies naturally within speech

DEEPFAKE/AI-GENERATED SPEECH INDICATORS:
1. Unnaturally consistent MFCC patterns (very low or very high std)
2. Spectral artifacts around formant transitions
3. Unnaturally smooth or robotic pitch contours
4. Consistent spectral rolloff patterns
5. Unnatural zero crossing rate patterns
6. Overly consistent RMS energy levels
7. Unnaturally regular tempo
8. Spectral flatness artifacts

IMPORTANT: Be conservative in labeling as FAKE. Only classify as FAKE if you see clear, multiple indicators of AI generation. When in doubt, classify as REAL.

Please provide your analysis in the following JSON format:
{{
    "verdict": "REAL" or "FAKE",
    "confidence": "HIGH", "MEDIUM", or "LOW",
    "reasoning": "Detailed explanation focusing on the most relevant features",
    "key_indicators": ["List the 2-3 most important features that influenced your decision"],
    "suspicious_patterns": ["Any patterns that raised concerns, if any"]
}}
"""
        return prompt
    
    def analyze_audio_with_llm(self, audio_path: str) -> Dict:
        """
        Analyze a single audio file using LLM.
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            Dict: LLM analysis results
        """
        try:
            # Extract features
            features = self.feature_extractor.extract_features(audio_path)
            
            if not features:
                raise ValueError(f"Failed to extract features from {audio_path}")
            
            # Create prompt
            prompt = self.create_llm_prompt(features)
            
            # Call LLM
            response = openai.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert audio forensics analyst."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,  # Low temperature for consistent results
                max_tokens=500
            )
            
            # Parse response
            llm_response = response.choices[0].message.content
            
            # Try to extract JSON from response
            try:
                # Find JSON in the response
                start_idx = llm_response.find('{')
                end_idx = llm_response.rfind('}') + 1
                json_str = llm_response[start_idx:end_idx]
                result = json.loads(json_str)
            except:
                # Fallback parsing
                result = {
                    "verdict": "UNKNOWN",
                    "confidence": "LOW",
                    "reasoning": llm_response,
                    "key_indicators": [],
                    "suspicious_patterns": []
                }
            
            # Add metadata
            result['filename'] = os.path.basename(audio_path)
            result['model_used'] = self.model
            result['timestamp'] = time.time()
            
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing {audio_path}: {str(e)}")
            return {
                "verdict": "ERROR",
                "confidence": "LOW",
                "reasoning": f"Analysis failed: {str(e)}",
                "filename": os.path.basename(audio_path),
                "model_used": self.model,
                "timestamp": time.time()
            }
    
    def batch_analyze_audio(self, audio_dir: str, label: str) -> List[Dict]:
        """
        Analyze all audio files in a directory.
        
        Args:
            audio_dir (str): Directory containing audio files
            label (str): Expected label for the audio files
            
        Returns:
            List[Dict]: List of analysis results
        """
        logger.info(f"Starting batch analysis of {audio_dir}")
        
        results = []
        wav_files = [f for f in os.listdir(audio_dir) if f.lower().endswith('.wav')]
        
        for filename in tqdm(wav_files, desc=f"Analyzing {label} files"):
            file_path = os.path.join(audio_dir, filename)
            result = self.analyze_audio_with_llm(file_path)
            result['expected_label'] = label
            results.append(result)
            
            # Add small delay to respect API rate limits
            time.sleep(0.1)
        
        # Save results
        results_df = pd.DataFrame(results)
        results_path = f'llm_results/analysis/{label}_llm_analysis.csv'
        results_df.to_csv(results_path, index=False)
        logger.info(f"Saved {len(results)} analysis results to {results_path}")
        
        return results
    
    def evaluate_accuracy(self, real_results: List[Dict], fake_results: List[Dict]) -> Dict:
        """
        Evaluate the accuracy of LLM predictions.
        
        Args:
            real_results (List[Dict]): Results from real audio analysis
            fake_results (List[Dict]): Results from fake audio analysis
            
        Returns:
            Dict: Accuracy metrics
        """
        all_results = real_results + fake_results
        
        correct_predictions = 0
        total_predictions = len(all_results)
        
        confusion_matrix = {
            'true_positives': 0,  # Correctly identified real
            'true_negatives': 0,  # Correctly identified fake
            'false_positives': 0, # Incorrectly identified as real
            'false_negatives': 0  # Incorrectly identified as fake
        }
        
        for result in all_results:
            predicted = result['verdict'].lower()
            expected = result['expected_label'].lower()
            
            if predicted == expected:
                correct_predictions += 1
                if expected == 'real':
                    confusion_matrix['true_positives'] += 1
                else:
                    confusion_matrix['true_negatives'] += 1
            else:
                if expected == 'real':
                    confusion_matrix['false_negatives'] += 1
                else:
                    confusion_matrix['false_positives'] += 1
        
        # Calculate metrics
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        precision = confusion_matrix['true_positives'] / (confusion_matrix['true_positives'] + confusion_matrix['false_positives']) if (confusion_matrix['true_positives'] + confusion_matrix['false_positives']) > 0 else 0
        recall = confusion_matrix['true_positives'] / (confusion_matrix['true_positives'] + confusion_matrix['false_negatives']) if (confusion_matrix['true_positives'] + confusion_matrix['false_negatives']) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'confusion_matrix': confusion_matrix,
            'total_predictions': total_predictions,
            'correct_predictions': correct_predictions
        }
        
        # Save metrics
        metrics_path = 'llm_results/analysis/accuracy_metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Accuracy evaluation completed:")
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1 Score: {f1_score:.4f}")
        
        return metrics

def main():
    """
    Main function to demonstrate LLM audio detection.
    """
    # Initialize detector (you'll need to set OPENAI_API_KEY environment variable)
    try:
        detector = LLMAudioDetector()
    except ValueError as e:
        logger.error(f"Initialization failed: {e}")
        logger.info("Please set your OpenAI API key: export OPENAI_API_KEY='your-api-key'")
        return
    
    # Define data directories
    real_audio_dir = "data/audio/real"
    fake_audio_dir = "data/audio/fake"
    
    # Check if directories exist
    if not os.path.exists(real_audio_dir):
        logger.error(f"Real audio directory not found: {real_audio_dir}")
        return
    
    if not os.path.exists(fake_audio_dir):
        logger.error(f"Fake audio directory not found: {fake_audio_dir}")
        return
    
    # Extract features and save to CSV
    logger.info("Extracting features for LLM analysis...")
    real_csv = detector.extract_and_save_features(real_audio_dir, "real")
    fake_csv = detector.extract_and_save_features(fake_audio_dir, "fake")
    
    # Analyze with LLM (limit to first 5 files each for testing)
    logger.info("Starting LLM analysis...")
    real_results = detector.batch_analyze_audio(real_audio_dir, "real")
    fake_results = detector.batch_analyze_audio(fake_audio_dir, "fake")
    
    # Evaluate accuracy
    logger.info("Evaluating accuracy...")
    metrics = detector.evaluate_accuracy(real_results, fake_results)
    
    logger.info("LLM audio detection analysis completed!")

if __name__ == "__main__":
    from tqdm import tqdm
    main() 