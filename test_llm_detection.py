#!/usr/bin/env python3

import os
import logging
import random
from llm_audio_detector import LLMAudioDetector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_individual_files():
    """
    Test LLM analysis on individual audio files.
    """
    # Initialize detector
    detector = LLMAudioDetector()
    
    # Test files
    test_files = [
        ("test/fake_voice_81.wav", "fake"),
        ("test/real_voice_81.wav", "real")
    ]
    
    logger.info("Starting LLM analysis of test files...")
    logger.info("=" * 50)
    
    results = []
    
    for file_path, expected_label in test_files:
        if os.path.exists(file_path):
            logger.info(f"\nAnalyzing: {os.path.basename(file_path)}")
            logger.info(f"Expected: {expected_label}")
            
            # Analyze with LLM
            result = detector.analyze_audio_with_llm(file_path)
            result['expected_label'] = expected_label
            
            # Display results
            logger.info(f"LLM Verdict: {result['verdict']}")
            logger.info(f"Confidence: {result['confidence']}")
            logger.info(f"Reasoning: {result['reasoning']}")
            
            # Check if correct
            is_correct = result['verdict'].lower() == expected_label.lower()
            logger.info(f"Result: {'✓ CORRECT' if is_correct else '✗ INCORRECT'}")
            
            results.append(result)
            
        else:
            logger.error(f"File not found: {file_path}")
    
    # Summary
    logger.info("\n" + "=" * 50)
    logger.info("SUMMARY:")
    correct = sum(1 for r in results if r['verdict'].lower() == r['expected_label'].lower())
    total = len(results)
    accuracy = (correct / total) * 100 if total > 0 else 0
    
    logger.info(f"Total files analyzed: {total}")
    logger.info(f"Correct predictions: {correct}")
    logger.info(f"Accuracy: {accuracy:.1f}%")
    
    return results

def test_larger_dataset(sample_size=10):
    """
    Test LLM analysis on a larger sample of files.
    
    Args:
        sample_size (int): Number of files to test from each category
    """
    # Initialize detector
    detector = LLMAudioDetector()
    
    # Get all test files
    test_dir = "test"
    fake_files = [f for f in os.listdir(test_dir) if f.startswith('fake_') and f.endswith('.wav')]
    real_files = [f for f in os.listdir(test_dir) if f.startswith('real_') and f.endswith('.wav')]
    
    logger.info(f"Found {len(fake_files)} fake files and {len(real_files)} real files")
    
    # Sample files for testing
    sampled_fake = random.sample(fake_files, min(sample_size, len(fake_files)))
    sampled_real = random.sample(real_files, min(sample_size, len(real_files)))
    
    test_files = []
    for fake_file in sampled_fake:
        test_files.append((os.path.join(test_dir, fake_file), "fake"))
    for real_file in sampled_real:
        test_files.append((os.path.join(test_dir, real_file), "real"))
    
    logger.info(f"Testing {len(test_files)} files ({len(sampled_fake)} fake, {len(sampled_real)} real)")
    logger.info("=" * 60)
    
    results = []
    correct_predictions = 0
    
    for i, (file_path, expected_label) in enumerate(test_files, 1):
        if os.path.exists(file_path):
            logger.info(f"\n[{i}/{len(test_files)}] Analyzing: {os.path.basename(file_path)}")
            logger.info(f"Expected: {expected_label}")
            
            # Analyze with LLM
            result = detector.analyze_audio_with_llm(file_path)
            result['expected_label'] = expected_label
            
            # Display results
            logger.info(f"LLM Verdict: {result['verdict']}")
            logger.info(f"Confidence: {result['confidence']}")
            
            # Check if correct
            is_correct = result['verdict'].lower() == expected_label.lower()
            if is_correct:
                correct_predictions += 1
                logger.info(f"Result: ✓ CORRECT")
            else:
                logger.info(f"Result: ✗ INCORRECT")
            
            results.append(result)
            
        else:
            logger.error(f"File not found: {file_path}")
    
    # Detailed statistics
    logger.info("\n" + "=" * 60)
    logger.info("DETAILED STATISTICS:")
    
    total = len(results)
    accuracy = (correct_predictions / total) * 100 if total > 0 else 0
    
    # Confusion matrix
    true_positives = sum(1 for r in results if r['verdict'].lower() == 'real' and r['expected_label'].lower() == 'real')
    true_negatives = sum(1 for r in results if r['verdict'].lower() == 'fake' and r['expected_label'].lower() == 'fake')
    false_positives = sum(1 for r in results if r['verdict'].lower() == 'real' and r['expected_label'].lower() == 'fake')
    false_negatives = sum(1 for r in results if r['verdict'].lower() == 'fake' and r['expected_label'].lower() == 'real')
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    logger.info(f"Total files analyzed: {total}")
    logger.info(f"Correct predictions: {correct_predictions}")
    logger.info(f"Accuracy: {accuracy:.1f}%")
    logger.info(f"Precision: {precision:.3f}")
    logger.info(f"Recall: {recall:.3f}")
    logger.info(f"F1 Score: {f1_score:.3f}")
    
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"True Positives (Real correctly identified): {true_positives}")
    logger.info(f"True Negatives (Fake correctly identified): {true_negatives}")
    logger.info(f"False Positives (Fake misidentified as Real): {false_positives}")
    logger.info(f"False Negatives (Real misidentified as Fake): {false_negatives}")
    
    # Confidence analysis
    high_conf_correct = sum(1 for r in results if r['confidence'] == 'HIGH' and r['verdict'].lower() == r['expected_label'].lower())
    high_conf_total = sum(1 for r in results if r['confidence'] == 'HIGH')
    high_conf_accuracy = (high_conf_correct / high_conf_total) * 100 if high_conf_total > 0 else 0
    
    logger.info(f"\nConfidence Analysis:")
    logger.info(f"High confidence predictions: {high_conf_total}")
    logger.info(f"High confidence accuracy: {high_conf_accuracy:.1f}%")
    
    return results

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "large":
        # Test larger dataset
        test_larger_dataset(sample_size=15)  # Test 15 files from each category
    else:
        # Test individual files
        test_individual_files() 