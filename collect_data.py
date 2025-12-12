"""
Data collection script for ASL gesture recognition.
This script captures hand landmarks from camera feed and saves them for training.
"""

import cv2
import numpy as np
import os
import pickle
from utils import HandLandmarkProcessor


class DataCollector:
    def __init__(self):
        self.processor = HandLandmarkProcessor()
        self.cap = cv2.VideoCapture(0)
        
        # Check if camera opened successfully
        if not self.cap.isOpened():
            raise IOError("Cannot open camera")
    
    def collect_gesture_data(self, gesture_name, num_samples=100):
        """
        Collect landmark data for a specific gesture
        """
        print(f"Collecting data for gesture: '{gesture_name}'")
        print(f"Target: {num_samples} samples")
        print("Position your hand in the gesture and press SPACE to start collection")
        print("Press 'q' to quit anytime")
        
        gesture_data = []
        collected_count = 0
        
        while collected_count < num_samples:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for natural movement
            frame = cv2.flip(frame, 1)
            
            # Get hand landmarks
            hand_landmarks_list = self.processor.get_hand_landmarks(frame)
            
            # Visualize landmarks on frame
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.processor.hands.process(image_rgb)
            annotated_frame = self.processor.draw_landmarks_on_image(frame.copy(), results)
            
            # Show status on frame
            cv2.putText(annotated_frame, f'Gesture: {gesture_name}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(annotated_frame, f'Samples: {collected_count}/{num_samples}', (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(annotated_frame, "Press SPACE to start, 'q' to quit", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
            cv2.imshow('Data Collection', annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space to start collection
                # Only collect if we have hand landmarks
                if len(hand_landmarks_list) > 0:
                    # Take the first hand (whichever is detected)
                    landmarks = hand_landmarks_list[0]
                    
                    # Normalize the landmarks (using wrist as reference)
                    normalized_landmarks = self.processor.normalize_landmarks(landmarks)
                    
                    if len(normalized_landmarks) > 0:
                        gesture_data.append({
                            'landmarks': normalized_landmarks,
                            'features': self.processor.extract_features(normalized_landmarks),
                            'gesture_name': gesture_name,
                            'timestamp': cv2.getTickCount()
                        })
                        
                        collected_count += 1
                        print(f"Collected sample {collected_count}/{num_samples}")
            
            elif key == ord('q'):
                break
        
        # Create data directory if it doesn't exist
        data_dir = f"data/mediapipe_landmarks/{gesture_name}"
        os.makedirs(data_dir, exist_ok=True)
        
        # Save the collected data
        data_file = os.path.join(data_dir, f"{gesture_name}_landmarks.pkl")
        with open(data_file, 'wb') as f:
            pickle.dump(gesture_data, f)
        
        print(f"Saved {collected_count} samples to {data_file}")
        return gesture_data
    
    def close(self):
        self.cap.release()
        cv2.destroyAllWindows()


def main():
    collector = DataCollector()
    
    print("ASL Gesture Data Collector")
    print("Enter the gesture name to collect:")
    gesture_name = input().strip()
    
    if not gesture_name:
        print("Invalid gesture name. Exiting.")
        return
    
    print(f"How many samples to collect for '{gesture_name}'? (default 100): ", end="")
    user_input = input().strip()
    num_samples = int(user_input) if user_input.isdigit() else 100
    
    try:
        collector.collect_gesture_data(gesture_name, num_samples)
    finally:
        collector.close()


if __name__ == "__main__":
    main()