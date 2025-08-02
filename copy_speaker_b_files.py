#!/usr/bin/env python3

import os
import shutil
from pathlib import Path
import logging
from typing import Tuple, List

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('speaker_b_copy.log')
    ]
)
logger = logging.getLogger(__name__)

def get_next_index(directory: Path, prefix: str) -> int:
    """
    Find the next available index by checking existing files.
    
    Args:
        directory (Path): Directory to check for existing files
        prefix (str): Prefix to look for (e.g., 'real_voice_' or 'fake_voice_')
    
    Returns:
        int: Next available index
    """
    # Find all existing files with the prefix
    existing_files = list(directory.glob(f"{prefix}*.wav"))
    
    if not existing_files:
        return 31  # Start at 31 as requested
    
    # Extract indices from filenames
    indices = []
    for file in existing_files:
        try:
            index = int(file.stem.split('_')[-1])
            indices.append(index)
        except (ValueError, IndexError):
            continue
    
    return max(indices) + 1 if indices else 31

def copy_and_rename_files(
    source_dir: Path,
    target_dir: Path,
    prefix: str,
    start_index: int = 31
) -> List[Tuple[str, str]]:
    """
    Copy and rename WAV files from source to target directory.
    
    Args:
        source_dir (Path): Source directory containing WAV files
        target_dir (Path): Target directory for copied files
        prefix (str): Prefix for renamed files
        start_index (int): Starting index for file numbering
    
    Returns:
        List[Tuple[str, str]]: List of (original_name, new_name) pairs
    """
    # Ensure target directory exists
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all WAV files from source directory
    wav_files = list(source_dir.glob("*.wav"))
    if not wav_files:
        logger.warning(f"No WAV files found in {source_dir}")
        return []
    
    # Get next available index
    next_index = get_next_index(target_dir, prefix)
    logger.info(f"Starting file numbering from index {next_index}")
    
    # Copy and rename files
    copied_files = []
    for wav_file in sorted(wav_files):
        # Create new filename
        new_name = f"{prefix}{next_index}.wav"
        target_path = target_dir / new_name
        
        # Check if target file already exists
        if target_path.exists():
            logger.warning(f"Target file already exists, skipping: {target_path}")
            continue
        
        try:
            # Copy file
            shutil.copy2(wav_file, target_path)
            copied_files.append((wav_file.name, new_name))
            logger.info(f"Copied and renamed: {wav_file.name} -> {new_name}")
            next_index += 1
            
        except Exception as e:
            logger.error(f"Error copying {wav_file}: {str(e)}")
    
    return copied_files

def main():
    """Main function to process both real and fake audio directories."""
    # Define source and target directories
    directories = [
        (
            Path("data_DL/real"),
            Path("data/audio/real"),
            "real_voice_"
        ),
        (
            Path("data_DL/fake"),
            Path("data/audio/fake"),
            "fake_voice_"
        )
    ]
    
    # Process each directory pair
    for source_dir, target_dir, prefix in directories:
        logger.info(f"\nProcessing {source_dir} -> {target_dir}")
        
        # Copy and rename files
        copied_files = copy_and_rename_files(
            source_dir=source_dir,
            target_dir=target_dir,
            prefix=prefix
        )
        
        # Log summary
        logger.info(f"Successfully copied {len(copied_files)} files")
        for original, new in copied_files:
            logger.info(f"  {original} -> {new}")
    
    logger.info("\nProcessing complete!")

if __name__ == "__main__":
    main() 