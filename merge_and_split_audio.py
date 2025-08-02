#!/usr/bin/env python3

import os
from pathlib import Path
from pydub import AudioSegment
import logging
from typing import List, Tuple
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('audio_merge_split.log')
    ]
)
logger = logging.getLogger(__name__)

def get_next_global_index(directory: Path, prefix: str) -> int:
    """
    Find the next available global index by checking existing files.
    
    Args:
        directory (Path): Directory to check for existing files
        prefix (str): Prefix to look for (e.g., 'real_voice_' or 'fake_voice_')
    
    Returns:
        int: Next available index
    """
    # Find all existing files with the prefix
    existing_files = list(directory.glob(f"{prefix}*.wav"))
    
    if not existing_files:
        return 0
    
    # Extract indices from filenames
    indices = []
    for file in existing_files:
        match = re.search(f'{prefix}(\d+)\.wav', file.name)
        if match:
            indices.append(int(match.group(1)))
    
    return max(indices) + 1 if indices else 0

def merge_audio_files(directory: Path, output_file: str) -> AudioSegment:
    """
    Merge all WAV files in a directory into a single audio stream.
    
    Args:
        directory (Path): Directory containing WAV files
        output_file (str): Name of the output file
        
    Returns:
        AudioSegment: Merged audio segment
    """
    try:
        # Get all WAV files, excluding already processed files
        wav_files = [f for f in directory.glob("*.wav") 
                    if not (f.name.startswith("real_voice_") or f.name.startswith("fake_voice_"))]
        
        if not wav_files:
            logger.warning(f"No WAV files found in {directory}")
            return None
        
        logger.info(f"Found {len(wav_files)} WAV files to merge in {directory}")
        
        # Load and concatenate audio files
        combined = AudioSegment.empty()
        for wav_file in sorted(wav_files):
            logger.info(f"Loading {wav_file}")
            audio = AudioSegment.from_wav(wav_file)
            combined += audio
        
        # Convert to mono and 16kHz
        combined = combined.set_channels(1)
        combined = combined.set_frame_rate(16000)
        
        # Save merged file
        output_path = directory / output_file
        combined.export(output_path, format="wav")
        logger.info(f"Saved merged audio to {output_path}")
        
        return combined
        
    except Exception as e:
        logger.error(f"Error merging audio files in {directory}: {str(e)}")
        return None

def split_audio_into_chunks(audio: AudioSegment, directory: Path, prefix: str, 
                          chunk_duration_ms: int = 30000) -> List[str]:
    """
    Split audio into 30-second chunks and save them.
    
    Args:
        audio (AudioSegment): Audio to split
        directory (Path): Directory to save chunks
        prefix (str): Prefix for chunk filenames
        chunk_duration_ms (int): Duration of each chunk in milliseconds
        
    Returns:
        List[str]: List of created chunk filenames
    """
    try:
        if audio is None:
            return []
        
        # Calculate number of chunks
        total_duration = len(audio)
        num_chunks = (total_duration + chunk_duration_ms - 1) // chunk_duration_ms
        
        # Get starting index
        start_index = get_next_global_index(directory, prefix)
        
        created_files = []
        
        # Split into chunks and save
        for i in range(num_chunks):
            start_ms = i * chunk_duration_ms
            end_ms = min((i + 1) * chunk_duration_ms, total_duration)
            
            # Extract chunk
            chunk = audio[start_ms:end_ms]
            
            # Create output filename
            output_file = directory / f"{prefix}{start_index + i}.wav"
            
            # Check if file already exists
            if output_file.exists():
                logger.warning(f"Chunk file already exists, skipping: {output_file}")
                continue
            
            # Export chunk
            chunk.export(output_file, format="wav")
            created_files.append(str(output_file))
            logger.info(f"Created chunk: {output_file}")
        
        return created_files
        
    except Exception as e:
        logger.error(f"Error splitting audio: {str(e)}")
        return []

def process_directory(directory: Path, prefix: str, merged_filename: str):
    """
    Process a directory by merging and splitting audio files.
    
    Args:
        directory (Path): Directory to process
        prefix (str): Prefix for chunk filenames
        merged_filename (str): Name for the merged file
    """
    try:
        # Check if directory exists
        if not directory.exists():
            logger.error(f"Directory not found: {directory}")
            return
        
        # Merge audio files
        logger.info(f"\nProcessing directory: {directory}")
        merged_audio = merge_audio_files(directory, merged_filename)
        
        if merged_audio:
            # Split into chunks
            created_chunks = split_audio_into_chunks(merged_audio, directory, prefix)
            logger.info(f"Created {len(created_chunks)} chunks in {directory}")
        
    except Exception as e:
        logger.error(f"Error processing directory {directory}: {str(e)}")

def main():
    """Main function to process both real and fake audio directories."""
    # Define directories and parameters
    directories = [
        (Path("data/audio/real"), "real_voice_", "real_merged.wav"),
        (Path("data/audio/fake"), "fake_voice_", "fake_merged.wav")
    ]
    
    # Process each directory
    for directory, prefix, merged_filename in directories:
        process_directory(directory, prefix, merged_filename)
    
    logger.info("\nProcessing complete!")

if __name__ == "__main__":
    main() 