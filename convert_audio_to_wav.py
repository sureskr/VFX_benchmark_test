#!/usr/bin/env python3

import os
from pathlib import Path
from pydub import AudioSegment
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def convert_audio_to_wav(input_path: str) -> None:
    """
    Convert audio files (.mp3 or .m4a) to WAV format in the same directory.
    Skips conversion if a .wav version already exists.
    Args:
        input_path (str): Path to the input audio file
    """
    try:
        # Get file extension and create output path
        file_path = Path(input_path)
        output_path = file_path.with_suffix('.wav')
        
        # Skip if WAV file already exists
        if output_path.exists():
            logger.info(f"Skipping {file_path.name} - WAV version already exists")
            return
        
        # Convert based on file extension
        if file_path.suffix.lower() == '.mp3':
            audio = AudioSegment.from_mp3(input_path)
        elif file_path.suffix.lower() == '.m4a':
            audio = AudioSegment.from_file(input_path, format="m4a")
        else:
            logger.warning(f"Unsupported file format: {file_path.name}")
            return
        
        # Export as WAV
        audio.export(output_path, format="wav")
        logger.info(f"Successfully converted {file_path.name} to WAV format")
        
    except Exception as e:
        logger.error(f"Error converting {input_path}: {str(e)}")

def process_directory(directory_path: str) -> None:
    """
    Process all .mp3 and .m4a audio files in a directory.
    Args:
        directory_path (str): Path to the directory containing audio files
    """
    try:
        # Ensure directory exists
        if not os.path.exists(directory_path):
            logger.error(f"Directory not found: {directory_path}")
            return
        
        # Process each file in the directory
        for file_path in Path(directory_path).glob('*'):
            if file_path.suffix.lower() in ['.mp3', '.m4a']:
                convert_audio_to_wav(str(file_path))
                
    except Exception as e:
        logger.error(f"Error processing directory {directory_path}: {str(e)}")

def main():
    """
    Main function to process audio files in the following folders:
      - verifaux_data/audio/real/
      - verifaux_data/audio/fake/
    Finds .mp3 and .m4a files and converts them to .wav if needed.
    """
    # Define directories to process (relative to project root)
    directories = [
        'verifaux_data/audio/real/',
        'verifaux_data/audio/fake/'
    ]
    
    # Process each directory
    for directory in directories:
        logger.info(f"Processing directory: {directory}")
        process_directory(directory)

if __name__ == "__main__":
    main() 