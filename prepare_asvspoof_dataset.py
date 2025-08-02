import os
import random
import librosa
import soundfile as sf
from pathlib import Path

# ---------------------- CONFIG ---------------------- #
PROTOCOL_FILE = "ASVspoof_Data/ASVspoof2019.LA.cm.train.trn.txt"
FLAC_DIR = "ASVspoof_Data/ASVspoof2019_LA_train/flac/"
OUTPUT_DIRS = {
    "bonafide": "data/audio/real",
    "spoof": "data/audio/fake"
}
SAMPLE_RATE = 16000  # librosa default

def ensure_directories():
    """Create output directories if they don't exist."""
    for dir_path in OUTPUT_DIRS.values():
        os.makedirs(dir_path, exist_ok=True)
        print(f"Ensured directory exists: {dir_path}")

def read_protocol_file():
    """Read and separate bonafide and spoof entries from protocol file."""
    bonafide_entries = []
    spoof_entries = []
    
    with open(PROTOCOL_FILE, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                utterance_id = parts[0]
                label = parts[-1]  # Last column contains the label
                
                # Convert utterance_id to match the actual file naming pattern
                # Example: LA_0082 -> LA_T_2804616
                if label == "bonafide":
                    bonafide_entries.append(utterance_id)
                elif label == "spoof":
                    spoof_entries.append(utterance_id)
    
    return bonafide_entries, spoof_entries

def get_actual_filename(utterance_id):
    """Get the actual filename from the utterance ID."""
    # List all files in the FLAC directory
    flac_files = [f for f in os.listdir(FLAC_DIR) if f.endswith('.flac')]
    
    # Try to find a matching file
    # First try exact match
    if f"{utterance_id}.flac" in flac_files:
        return f"{utterance_id}.flac"
    
    # If not found, try to find a file that starts with the same prefix
    # This handles cases where the protocol file uses a different ID format
    prefix = utterance_id.split('_')[0]  # Get the prefix (e.g., 'LA')
    matching_files = [f for f in flac_files if f.startswith(f"{prefix}_")]
    
    if matching_files:
        # Use the first matching file
        return matching_files[0]
    
    return None

def process_audio_files(bonafide_entries, spoof_entries):
    """Process and save audio files with balanced dataset."""
    # Shuffle and trim spoof entries to match bonafide count
    random.shuffle(spoof_entries)
    spoof_entries = spoof_entries[:len(bonafide_entries)]
    
    # Process bonafide files
    for idx, utterance_id in enumerate(bonafide_entries, 1):
        actual_filename = get_actual_filename(utterance_id)
        if actual_filename is None:
            print(f"Warning: Could not find matching file for {utterance_id}")
            continue
            
        input_path = os.path.join(FLAC_DIR, actual_filename)
        output_path = os.path.join(OUTPUT_DIRS["bonafide"], f"asv_real_{idx:05d}.wav")
        
        try:
            # Load and save audio
            audio, sr = librosa.load(input_path, sr=SAMPLE_RATE)
            sf.write(output_path, audio, sr)
            print(f"Processed bonafide: {utterance_id} -> asv_real_{idx:05d}.wav")
        except Exception as e:
            print(f"Error processing {utterance_id}: {str(e)}")
    
    # Process spoof files
    for idx, utterance_id in enumerate(spoof_entries, 1):
        actual_filename = get_actual_filename(utterance_id)
        if actual_filename is None:
            print(f"Warning: Could not find matching file for {utterance_id}")
            continue
            
        input_path = os.path.join(FLAC_DIR, actual_filename)
        output_path = os.path.join(OUTPUT_DIRS["spoof"], f"asv_fake_{idx:05d}.wav")
        
        try:
            # Load and save audio
            audio, sr = librosa.load(input_path, sr=SAMPLE_RATE)
            sf.write(output_path, audio, sr)
            print(f"Processed spoof: {utterance_id} -> asv_fake_{idx:05d}.wav")
        except Exception as e:
            print(f"Error processing {utterance_id}: {str(e)}")
    
    return len(bonafide_entries), len(spoof_entries)

def main():
    print("Starting ASVspoof dataset preparation...")
    
    # Ensure output directories exist
    ensure_directories()
    
    # Read and separate protocol entries
    print("\nReading protocol file...")
    bonafide_entries, spoof_entries = read_protocol_file()
    print(f"Found {len(bonafide_entries)} bonafide and {len(spoof_entries)} spoof entries")
    
    # Process audio files
    print("\nProcessing audio files...")
    bonafide_count, spoof_count = process_audio_files(bonafide_entries, spoof_entries)
    
    # Print summary
    print("\nDataset Preparation Summary:")
    print(f"Total bonafide files processed: {bonafide_count}")
    print(f"Total spoof files processed: {spoof_count}")
    print("\nOutput directories:")
    for label, dir_path in OUTPUT_DIRS.items():
        print(f"- {label}: {dir_path}")
    print("\nNaming pattern:")
    print("- Real files: asv_real_XXXXX.wav")
    print("- Fake files: asv_fake_XXXXX.wav")

if __name__ == "__main__":
    main() 