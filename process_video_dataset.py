import os
import logging
from pathlib import Path
from moviepy.editor import VideoFileClip
from typing import List, Dict, Tuple
import json
from datetime import datetime

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('video_processing.log'),
        logging.StreamHandler()
    ]
)

class VideoProcessor:
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.input_dir = self.project_root / "data" / "video"
        self.output_dir = self.project_root / "data" / "video_split"
        self.segment_duration = 20  # seconds
        self.min_segment_duration = 5  # seconds
        self.processed_files = []

    def setup_directories(self):
        """Create necessary directories if they don't exist."""
        for dir_path in [
            self.input_dir / "real",
            self.input_dir / "fake",
            self.output_dir / "real",
            self.output_dir / "fake"
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)
            logging.info(f"Ensured directory exists: {dir_path}")

    def get_video_files(self) -> Dict[str, List[Path]]:
        """Get all video files from real and fake directories."""
        video_files = {
            "real": list((self.input_dir / "real").glob("*.mp4")),
            "fake": list((self.input_dir / "fake").glob("*.mp4"))
        }
        return video_files

    def process_video(self, video_path: Path, label: str) -> List[Dict]:
        """Process a single video file into segments."""
        try:
            video = VideoFileClip(str(video_path))
            duration = video.duration
            segments = []
            
            # Calculate number of complete segments
            num_segments = int(duration // self.segment_duration)
            
            for i in range(num_segments):
                start_time = i * self.segment_duration
                end_time = (i + 1) * self.segment_duration
                
                # Create segment
                segment = video.subclip(start_time, end_time)
                
                # Generate output filename
                original_name = video_path.stem
                output_name = f"{label}_{original_name}_part_{int(start_time)}-{int(end_time)}.mp4"
                output_path = self.output_dir / label / output_name
                
                # Write segment with specified codecs
                segment.write_videofile(
                    str(output_path),
                    codec='libx264',
                    audio_codec='aac',
                    temp_audiofile='temp-audio.m4a',
                    remove_temp=True
                )
                
                segments.append({
                    "filename": output_name,
                    "duration": self.segment_duration,
                    "label": label,
                    "original_file": str(video_path),
                    "start_time": start_time,
                    "end_time": end_time
                })
                
                logging.info(f"Created segment: {output_name}")
            
            # Handle remaining duration if it's long enough
            remaining_duration = duration % self.segment_duration
            if remaining_duration >= self.min_segment_duration:
                start_time = num_segments * self.segment_duration
                end_time = duration
                
                segment = video.subclip(start_time, end_time)
                output_name = f"{label}_{original_name}_part_{int(start_time)}-{int(end_time)}.mp4"
                output_path = self.output_dir / label / output_name
                
                segment.write_videofile(
                    str(output_path),
                    codec='libx264',
                    audio_codec='aac',
                    temp_audiofile='temp-audio.m4a',
                    remove_temp=True
                )
                
                segments.append({
                    "filename": output_name,
                    "duration": remaining_duration,
                    "label": label,
                    "original_file": str(video_path),
                    "start_time": start_time,
                    "end_time": end_time
                })
                
                logging.info(f"Created final segment: {output_name}")
            
            video.close()
            return segments
            
        except Exception as e:
            logging.error(f"Error processing {video_path}: {str(e)}")
            return []

    def process_all_videos(self):
        """Process all videos in the input directories."""
        self.setup_directories()
        video_files = self.get_video_files()
        
        for label, files in video_files.items():
            logging.info(f"Processing {len(files)} {label} videos...")
            for video_path in files:
                segments = self.process_video(video_path, label)
                self.processed_files.extend(segments)
        
        # Save processing report
        self.save_report()

    def save_report(self):
        """Save a report of all processed files."""
        report = {
            "timestamp": datetime.now().isoformat(),
            "total_segments": len(self.processed_files),
            "segments": self.processed_files
        }
        
        report_path = self.project_root / "data" / "video_split" / "processing_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logging.info(f"Processing report saved to: {report_path}")

def main():
    # Get the project root directory (assuming script is in project root)
    project_root = Path(__file__).parent
    
    processor = VideoProcessor(project_root)
    processor.process_all_videos()

if __name__ == "__main__":
    main() 