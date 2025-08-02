import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from pathlib import Path
from typing import Dict, List, Tuple
import json
from datetime import datetime
import logging
from tqdm import tqdm

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('video_feature_extraction.log'),
        logging.StreamHandler()
    ]
)

class VideoFeatureExtractor:
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.input_dir = self.project_root / "data" / "video"
        self.output_dir = self.project_root / "models"
        self.feature_file = self.output_dir / "video_features.csv"
        
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Define landmark indices for different facial features
        # Updated indices based on MediaPipe Face Mesh documentation
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        self.MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375]
        self.LEFT_IRIS = [474, 475, 476, 477]  # Updated iris indices
        self.RIGHT_IRIS = [469, 470, 471, 472]  # Updated iris indices
        
        # Initialize feature storage
        self.features = []
        
    def setup_directories(self):
        """Ensure output directory exists."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Ensured directory exists: {self.output_dir}")
    
    def get_video_files(self) -> Dict[str, List[Path]]:
        """Get all video files from real and fake directories."""
        video_files = {
            "real": list((self.input_dir / "real").glob("*.mp4")),
            "fake": list((self.input_dir / "fake").glob("*.mp4"))
        }
        return video_files
    
    def calculate_blink_rate(self, eye_landmarks: List[List[float]], fps: float) -> float:
        """Calculate blink rate (blinks per 20 seconds)."""
        try:
            blinks = 0
            prev_eye_height = None
            blink_threshold = 0.3  # Threshold for blink detection
            
            for landmarks in eye_landmarks:
                # Calculate eye aspect ratio
                left_eye = np.array([landmarks[i] for i in self.LEFT_EYE])
                right_eye = np.array([landmarks[i] for i in self.RIGHT_EYE])
                
                # Calculate eye height/width ratio
                left_height = np.linalg.norm(left_eye[1] - left_eye[4])
                left_width = np.linalg.norm(left_eye[0] - left_eye[3])
                right_height = np.linalg.norm(right_eye[1] - right_eye[4])
                right_width = np.linalg.norm(right_eye[0] - right_eye[3])
                
                eye_ratio = (left_height + right_height) / (2 * (left_width + right_width))
                
                if prev_eye_height is not None:
                    if prev_eye_height > blink_threshold and eye_ratio < blink_threshold:
                        blinks += 1
                
                prev_eye_height = eye_ratio
            
            # Convert to blinks per 20 seconds
            duration = len(eye_landmarks) / fps
            return (blinks / duration) * 20 if duration > 0 else 0.0
        except Exception as e:
            logging.error(f"Error calculating blink rate: {str(e)}")
            return 0.0
    
    def calculate_expression_variance(self, landmarks: List[List[float]]) -> float:
        """Calculate variance in mouth and eye landmarks."""
        try:
            mouth_vars = []
            eye_vars = []
            
            for frame_landmarks in landmarks:
                # Mouth variance
                mouth_points = np.array([frame_landmarks[i] for i in self.MOUTH])
                mouth_vars.append(np.var(mouth_points))
                
                # Eye variance
                left_eye = np.array([frame_landmarks[i] for i in self.LEFT_EYE])
                right_eye = np.array([frame_landmarks[i] for i in self.RIGHT_EYE])
                eye_vars.append(np.var(np.concatenate([left_eye, right_eye])))
            
            return np.mean(mouth_vars + eye_vars) if mouth_vars and eye_vars else 0.0
        except Exception as e:
            logging.error(f"Error calculating expression variance: {str(e)}")
            return 0.0
    
    def calculate_head_pose_variance(self, landmarks: List[List[float]]) -> float:
        """Calculate variance in head pose (yaw/pitch/roll)."""
        try:
            pose_vars = []
            
            for frame_landmarks in landmarks:
                # Use nose bridge and chin points to estimate head pose
                nose_bridge = np.array([frame_landmarks[1], frame_landmarks[4]])
                chin = np.array([frame_landmarks[152]])
                
                # Calculate angles
                dx = nose_bridge[1][0] - nose_bridge[0][0]
                dy = nose_bridge[1][1] - nose_bridge[0][1]
                dz = chin[0][2] - nose_bridge[1][2]
                
                yaw = np.arctan2(dx, dz)
                pitch = np.arctan2(dy, dz)
                roll = np.arctan2(dx, dy)
                
                pose_vars.append([yaw, pitch, roll])
            
            return np.var(pose_vars) if pose_vars else 0.0
        except Exception as e:
            logging.error(f"Error calculating head pose variance: {str(e)}")
            return 0.0
    
    def calculate_motion_flow_variance(self, frames: List[np.ndarray]) -> float:
        """Calculate variance in optical flow."""
        try:
            flow_vars = []
            prev_gray = None
            
            for frame in frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if prev_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    flow_vars.append(np.var(flow))
                
                prev_gray = gray
            
            return np.mean(flow_vars) if flow_vars else 0.0
        except Exception as e:
            logging.error(f"Error calculating motion flow variance: {str(e)}")
            return 0.0
    
    def calculate_skin_tone_variation(self, frames: List[np.ndarray], landmarks: List[List[float]]) -> float:
        """Calculate variation in skin tone color histogram."""
        try:
            hist_vars = []
            
            for frame, frame_landmarks in zip(frames, landmarks):
                # Extract face region
                face_points = np.array([frame_landmarks[i] for i in range(468)])
                x, y, w, h = cv2.boundingRect(face_points.astype(np.int32))
                
                if x >= 0 and y >= 0 and w > 0 and h > 0:
                    face_roi = frame[y:y+h, x:x+w]
                    if face_roi.size > 0:
                        # Convert to HSV and calculate histogram
                        hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
                        hist = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
                        hist_vars.append(np.var(hist))
            
            return np.mean(hist_vars) if hist_vars else 0.0
        except Exception as e:
            logging.error(f"Error calculating skin tone variation: {str(e)}")
            return 0.0
    
    def calculate_eye_gaze_drift(self, landmarks: List[List[float]]) -> float:
        """Calculate drift in eye gaze (iris position)."""
        try:
            gaze_drifts = []
            prev_iris_pos = None
            
            for frame_landmarks in landmarks:
                # Calculate iris positions using updated indices
                left_iris = np.mean([frame_landmarks[i] for i in self.LEFT_IRIS], axis=0)
                right_iris = np.mean([frame_landmarks[i] for i in self.RIGHT_IRIS], axis=0)
                iris_pos = np.mean([left_iris, right_iris], axis=0)
                
                if prev_iris_pos is not None:
                    drift = np.linalg.norm(iris_pos - prev_iris_pos)
                    gaze_drifts.append(drift)
                
                prev_iris_pos = iris_pos
            
            return np.mean(gaze_drifts) if gaze_drifts else 0.0
        except Exception as e:
            logging.error(f"Error calculating eye gaze drift: {str(e)}")
            return 0.0
    
    def extract_features(self, video_path: Path, label: str) -> Dict:
        """Extract all features from a video file."""
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                logging.error(f"Could not open video file: {video_path}")
                return None
                
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            frames = []
            landmarks_list = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Convert to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb_frame)
                
                if results.multi_face_landmarks:
                    landmarks = [[lm.x, lm.y, lm.z] for lm in results.multi_face_landmarks[0].landmark]
                    landmarks_list.append(landmarks)
                    frames.append(frame)
            
            cap.release()
            
            if not landmarks_list:
                logging.warning(f"No face detected in {video_path}")
                return None
            
            features = {
                "filename": video_path.name,
                "blink_rate": self.calculate_blink_rate(landmarks_list, fps),
                "expression_variance": self.calculate_expression_variance(landmarks_list),
                "head_pose_variance": self.calculate_head_pose_variance(landmarks_list),
                "motion_flow_variance": self.calculate_motion_flow_variance(frames),
                "skin_tone_variation": self.calculate_skin_tone_variation(frames, landmarks_list),
                "eye_gaze_drift": self.calculate_eye_gaze_drift(landmarks_list),
                "label": 1 if label == "real" else 0
            }
            
            return features
        except Exception as e:
            logging.error(f"Error processing video {video_path}: {str(e)}")
            return None
    
    def process_all_videos(self):
        """Process all videos and save features to CSV."""
        try:
            self.setup_directories()
            video_files = self.get_video_files()
            
            for label, files in video_files.items():
                logging.info(f"Processing {len(files)} {label} videos...")
                for video_path in tqdm(files, desc=f"Processing {label} videos"):
                    features = self.extract_features(video_path, label)
                    if features:
                        self.features.append(features)
            
            if not self.features:
                logging.error("No features were extracted from any videos")
                return
            
            # Save features to CSV
            df = pd.DataFrame(self.features)
            df.to_csv(self.feature_file, index=False)
            logging.info(f"Features saved to: {self.feature_file}")
            
            # Save feature order
            feature_order = {
                "features": list(df.columns),
                "timestamp": datetime.now().isoformat()
            }
            with open(self.output_dir / "feature_order.json", "w") as f:
                json.dump(feature_order, f, indent=2)
            logging.info("Feature order saved to: feature_order.json")
        except Exception as e:
            logging.error(f"Error in process_all_videos: {str(e)}")

def main():
    try:
        # Get the project root directory (assuming script is in project root)
        project_root = Path(__file__).parent
        
        extractor = VideoFeatureExtractor(project_root)
        extractor.process_all_videos()
    except Exception as e:
        logging.error(f"Error in main: {str(e)}")

if __name__ == "__main__":
    main() 