#!/usr/bin/env python3

import os
import re
import logging
from ml_pipeline import AudioProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('test_ml_pipeline.log')
    ]
)

def infer_label_from_filename(filename: str) -> str:
    """
    Infer the expected label from the filename.
    
    Args:
        filename (str): Name of the audio file
        
    Returns:
        str: 'real' or 'fake' if label can be inferred, None otherwise
    """
    name = filename.lower()
    if "_r" in name:
        return "real"
    elif "_f" in name:
        return "fake"
    else:
        return None  # Unknown or invalid label

def test_audio_processing(model_type: str, test_file: str, expected_label: str):
    """
    Test audio processing with specified model type.
    
    Args:
        model_type (str): Type of model to use ('lr' or 'rf')
        test_file (str): Path to the test audio file
        expected_label (str): Expected label for the audio file
    """
    try:
        # Initialize processor with specified model type
        processor = AudioProcessor(model_type=model_type)
        
        # Process the audio file
        result = processor.process_audio(test_file)
        
        # Log results
        logging.info(f"\nResults using {model_type.upper()} model:")
        logging.info(f"File: {os.path.basename(test_file)}")
        logging.info(f"Expected: {expected_label}")
        logging.info(f"Predicted: {result['label']}")
        logging.info(f"Confidence: {result['confidence_score']:.4f}")
        logging.info(f"Model Type: {result['model_type']}")
        
        # Check if prediction matches expected label
        is_correct = result['label'] == expected_label
        logging.info(f"Result: {'✓ Correct' if is_correct else '✗ Incorrect'}")
        
        return is_correct
        
    except Exception as e:
        logging.error(f"Error testing {model_type} model on {test_file}: {str(e)}")
        raise

def main():
    """
    Main function to test both model types.
    """
    # Test directory
    test_folder = "test"
    
    # Get all WAV files
    wav_files = [f for f in os.listdir(test_folder) if f.lower().endswith('.wav')]
    logging.info(f"Total .wav test files found: {len(wav_files)}")
    
    # Test both model types
    for model_type in ['lr', 'rf']:
        logging.info(f"\n{'='*50}")
        logging.info(f"Testing {model_type.upper()} model")
        logging.info(f"{'='*50}")
        
        correct_predictions = 0
        total_files = 0
        
        # Process each file
        for filename in sorted(wav_files):
            # Infer label from filename
            expected_label = infer_label_from_filename(filename)
            if expected_label is None:
                logging.warning(f"Skipping file without recognizable label: {filename}")
                continue
            
            # Process file
            file_path = os.path.join(test_folder, filename)
            is_correct = test_audio_processing(model_type, file_path, expected_label)
            
            if is_correct:
                correct_predictions += 1
            total_files += 1
        
        # Log summary for this model
        if total_files > 0:
            accuracy = (correct_predictions / total_files) * 100
            logging.info(f"\n{model_type.upper()} Model Summary:")
            logging.info(f"Total files processed: {total_files}")
            logging.info(f"Correct predictions: {correct_predictions}")
            logging.info(f"Accuracy: {accuracy:.1f}%")

if __name__ == "__main__":
    main() 