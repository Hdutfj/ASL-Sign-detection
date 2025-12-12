import cv2
import numpy as np
from utils import HandLandmarkProcessor
import pickle
import pyttsx3
import threading
import queue
import time
from collections import deque


class ASLGestureDetector:
    """
    Real-time ASL gesture detection system
    """
    def __init__(self, model_path="models/asl_gesture_model.pkl"):
        self.processor = HandLandmarkProcessor()
        self.model = None
        self.label_map = {}
        self.reverse_label_map = {}
        self.is_trained = False
        self.load_model(model_path)
        
        # Text to speech engine
        self.tts_engine = pyttsx3.init()
        self.setup_tts()
        
        # Buffer for temporal smoothing
        self.gesture_buffer = deque(maxlen=5)  # Store last 5 predictions
        self.text_buffer = ""
        self.last_gesture_time = time.time()
        self.gesture_cooldown = 1.0  # 1 second cooldown between gestures
        
        # Queue for TTS thread
        self.tts_queue = queue.Queue()

    def setup_tts(self):
        """
        Configure text-to-speech engine
        """
        self.tts_engine.setProperty('rate', 150)  # Speed of speech
        self.tts_engine.setProperty('volume', 0.9)  # Volume level (0.0-1.0)

    def load_model(self, filepath):
        """
        Load a trained model from disk
        """
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.label_map = model_data['label_map']
            self.reverse_label_map = model_data['reverse_label_map']
            self.is_trained = model_data['is_trained']
            
            print(f"Detection model loaded from {filepath}")
        except FileNotFoundError:
            print(f"Model file {filepath} not found. Please train the model first.")
            print("Run python train_model.py to create the model.")

    def smooth_prediction(self, gesture):
        """
        Smooth gesture predictions over time to reduce noise
        """
        self.gesture_buffer.append(gesture)
        
        # Simple majority vote among recent predictions
        if len(self.gesture_buffer) == self.gesture_buffer.maxlen:
            # Count occurrences of each gesture
            unique_gestures = list(set(self.gesture_buffer))
            gesture_counts = {g: self.gesture_buffer.count(g) for g in unique_gestures}
            
            # Return the most frequent gesture
            return max(gesture_counts, key=gesture_counts.get)
        else:
            return gesture

    def detect_gesture(self, frame):
        """
        Detect gesture in the current frame
        """
        if not self.is_trained:
            return None, 0.0
        
        # Extract hand landmarks
        hand_landmarks_list = self.processor.get_hand_landmarks(frame)
        
        if len(hand_landmarks_list) == 0:
            return None, 0.0
        
        # For now, process the first hand detected
        hand_landmarks = hand_landmarks_list[0]
        
        # Predict gesture
        try:
            gesture_name, confidence = self.predict_gesture(hand_landmarks)
            
            # Apply smoothing
            smoothed_gesture = self.smooth_prediction(gesture_name)
            
            return smoothed_gesture, confidence
        except Exception as e:
            print(f"Error predicting gesture: {e}")
            return None, 0.0

    def predict_gesture(self, landmarks):
        """
        Predict the gesture from hand landmarks
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        if len(landmarks) == 0:
            return None, 0.0
        
        # Normalize landmarks
        normalized_landmarks = self.processor.normalize_landmarks(landmarks)
        
        # Extract features
        features_vector = self.processor.extract_features(normalized_landmarks)
        
        # Predict
        prediction = self.model.predict([features_vector])[0]
        confidence = max(self.model.predict_proba([features_vector])[0])
        
        gesture_name = self.reverse_label_map[prediction]
        
        return gesture_name, confidence

    def speak_text(self, text):
        """
        Speak the given text in a separate thread
        """
        def speak():
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        
        # Run in a separate thread to prevent blocking
        tts_thread = threading.Thread(target=speak)
        tts_thread.daemon = True
        tts_thread.start()

    def process_frame(self, frame):
        """
        Process a single frame and return the annotated frame
        """
        # Detect gesture in the current frame
        gesture, confidence = self.detect_gesture(frame)
        
        # Draw landmarks on the frame
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.processor.hands.process(image_rgb)
        annotated_frame = self.processor.draw_landmarks_on_image(frame.copy(), results)
        
        # Display gesture info on frame
        if gesture and confidence > 0.6:  # Only show if confidence is high enough
            current_time = time.time()
            
            # Check if enough time has passed since last gesture
            if current_time - self.last_gesture_time > self.gesture_cooldown:
                # Add to text buffer
                self.text_buffer += gesture + " "
                self.last_gesture_time = current_time
                
                # Speak the detected gesture
                self.speak_text(gesture)
        
        # Show gesture and confidence on the frame
        if gesture:
            cv2.putText(annotated_frame, f'Gesture: {gesture}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(annotated_frame, f'Conf: {confidence:.2f}', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Show accumulated text
        cv2.putText(annotated_frame, f'Text: {self.text_buffer[-50:]}', (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        return annotated_frame

    def run_detection(self):
        """
        Run the real-time gesture detection
        """
        if not self.is_trained:
            print("Model not loaded. Exiting.")
            return
        
        # Open camera
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Cannot open camera")
            return
        
        print("Starting real-time ASL gesture detection. Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Can't receive frame. Exiting ...")
                break
            
            # Process the frame
            processed_frame = self.process_frame(frame)
            
            # Display the frame
            cv2.imshow('ASL Gesture Detection', processed_frame)
            
            # Exit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()


def main():
    detector = ASLGestureDetector()
    detector.run_detection()


if __name__ == "__main__":
    main()