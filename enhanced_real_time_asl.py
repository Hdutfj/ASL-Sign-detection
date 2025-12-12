"""
Enhanced Real-time ASL Sign Recognition System
This script recognizes complete ASL signs and displays their meaningful text
"""
import cv2
import numpy as np
import pickle
import os
import pyttsx3
import threading
import time
from collections import deque
from utils import HandLandmarkProcessor
import queue
import mediapipe as mp


class EnhancedASLRealTimeSignDetector:
    """
    Enhanced real-time ASL sign detection system that recognizes complete signs and displays their meanings
    """
    def __init__(self, model_path="models/enhanced_asl_model.pkl"):
        self.processor = HandLandmarkProcessor()
        self.model = None
        self.scaler = None
        self.label_map = {}
        self.reverse_label_map = {}
        self.sign_meanings = {}
        self.is_trained = False
        self.model_type = 'rf'

        # Load the trained enhanced model
        self.load_model(model_path)

        # Text to speech engine
        self.tts_engine = pyttsx3.init()
        self.setup_tts()

        # TTS queue for thread safety
        self.tts_queue = queue.Queue()
        self.tts_stop_event = threading.Event()
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

        # Buffer for temporal smoothing
        self.gesture_buffer = deque(maxlen=5)  # Increased buffer size
        self.last_prediction_time = time.time()
        self.prediction_cooldown = 0.3  # Reduced cooldown for more responsive detection
        self.prediction_history = deque(maxlen=10)  # Track history for smoothing

        # Initialize MediaPipe Hands for real-time detection
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )

    def setup_tts(self):
        """
        Configure text-to-speech engine
        """
        self.tts_engine.setProperty('rate', 150)  # Speed of speech
        self.tts_engine.setProperty('volume', 0.9)  # Volume level (0.0-1.0)

    def load_model(self, filepath):
        """
        Load a trained enhanced model from disk
        """
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)

            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_map = model_data['label_map']
            self.reverse_label_map = model_data['reverse_label_map']
            self.sign_meanings = model_data['meaning_map']
            self.is_trained = model_data['is_trained']
            self.model_type = model_data.get('model_type', 'rf')

            print(f"Enhanced sign detection model loaded from {filepath}")
        except FileNotFoundError:
            print(f"Model file {filepath} not found. Please train the model first.")
            raise

    def extract_enhanced_features(self, hand_landmarks):
        """
        Extract enhanced features from hand landmarks (must match training features)
        """
        if not hand_landmarks or len(hand_landmarks) < 21:
            return []

        features = []
        
        # Convert landmarks to numpy array
        landmarks = np.array(hand_landmarks)
        
        # 1. Distance-based features
        for i in range(len(landmarks)):
            for j in range(i+1, len(landmarks)):
                dist = np.linalg.norm(landmarks[i] - landmarks[j])
                features.append(dist)
        
        # 2. Angle-based features
        for i in range(len(landmarks)):
            for j in range(i+1, len(landmarks)):
                for k in range(j+1, len(landmarks)):
                    v1 = landmarks[i] - landmarks[j]
                    v2 = landmarks[k] - landmarks[j]
                    
                    # Calculate angle between vectors
                    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
                    features.append(angle)
        
        # 3. Relative position features (normalized positions with respect to wrist)
        wrist = landmarks[0]  # Wrist is always index 0
        for i in range(1, len(landmarks)):
            rel_pos = landmarks[i] - wrist
            features.extend(rel_pos)
        
        # 4. Finger tip to palm distances
        palm_center = np.mean(landmarks[[0, 1, 5, 9, 13, 17]], axis=0)
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
        for tip_idx in finger_tips:
            dist = np.linalg.norm(landmarks[tip_idx] - palm_center)
            features.append(dist)
        
        # 5. Finger joint angles
        finger_indices = [
            [0, 1, 2, 3, 4],    # Thumb
            [0, 5, 6, 7, 8],    # Index
            [0, 9, 10, 11, 12], # Middle
            [0, 13, 14, 15, 16],# Ring
            [0, 17, 18, 19, 20] # Pinky
        ]
        
        for finger in finger_indices:
            for i in range(len(finger)-2):
                if finger[i] < len(landmarks) and finger[i+1] < len(landmarks) and finger[i+2] < len(landmarks):
                    v1 = landmarks[finger[i]] - landmarks[finger[i+1]]
                    v2 = landmarks[finger[i+2]] - landmarks[finger[i+1]]
                    
                    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
                    features.append(angle)
        
        # 6. Hand shape features
        key_points = [0, 4, 8, 12, 16, 20]  # Wrist and finger tips
        for i in range(len(key_points)):
            for j in range(i+1, len(key_points)):
                for k in range(j+1, len(key_points)):
                    if key_points[i] < len(landmarks) and key_points[j] < len(landmarks) and key_points[k] < len(landmarks):
                        a, b, c = landmarks[key_points[i]], landmarks[key_points[j]], landmarks[key_points[k]]
                        area = 0.5 * np.linalg.norm(np.cross(b-a, c-a))
                        features.append(area)
        
        return features

    def smooth_prediction_advanced(self, gesture, confidence):
        """
        Advanced smoothing using both gesture and confidence
        """
        if gesture is not None and confidence > 0.3:  # Only add if confidence is reasonable
            self.prediction_history.append((gesture, confidence))

        # If we have enough predictions, apply smoothing
        if len(self.prediction_history) >= 3:
            # Get the last N predictions
            recent_predictions = list(self.prediction_history)
            
            # Group by gesture and weight by confidence
            gesture_weights = {}
            for g, conf in recent_predictions:
                if g not in gesture_weights:
                    gesture_weights[g] = []
                gesture_weights[g].append(conf)
            
            # Average confidence for each gesture
            avg_confidences = {g: np.mean(confs) for g, confs in gesture_weights.items()}
            
            # Return gesture with highest average confidence
            best_gesture = max(avg_confidences, key=avg_confidences.get)
            best_confidence = avg_confidences[best_gesture]
            
            # Only return if confidence is above threshold
            if best_confidence > 0.4:
                return best_gesture, best_confidence
        
        # If not enough data or low confidence, return original
        return gesture, confidence

    def predict_sign(self, landmarks):
        """
        Predict the ASL sign from hand landmarks using enhanced features
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        if len(landmarks) == 0:
            return None, 0.0

        # Extract enhanced features
        features_vector = self.extract_enhanced_features(landmarks)

        if len(features_vector) == 0:
            return None, 0.0

        # Scale features
        features_scaled = self.scaler.transform([features_vector])

        # Predict
        prediction = self.model.predict(features_scaled)[0]
        confidence = max(self.model.predict_proba(features_scaled)[0])

        sign_label = self.reverse_label_map[prediction]

        return sign_label, confidence

    def get_sign_meaning(self, sign_label):
        """
        Get the meaningful text for a sign label
        """
        meaning = self.sign_meanings.get(sign_label)
        if meaning:
            return meaning
        return sign_label  # Fallback to label if no meaning defined

    def detect_sign(self, frame):
        """
        Detect ASL sign in the current frame with enhanced processing
        """
        if not self.is_trained:
            return None, None, 0.0

        # Process frame with MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)

        if not results.multi_hand_landmarks:
            return None, None, 0.0

        # For now, process the first hand detected
        hand_landmarks_data = []
        for hand_landmarks in results.multi_hand_landmarks:
            hand_data = []
            for landmark in hand_landmarks.landmark:
                hand_data.append([landmark.x, landmark.y, landmark.z])
            hand_landmarks_data.append(hand_data)

        if not hand_landmarks_data:
            return None, None, 0.0

        hand_landmarks = hand_landmarks_data[0]

        # Predict sign
        try:
            sign_label, raw_confidence = self.predict_sign(hand_landmarks)

            # Apply advanced smoothing
            smoothed_sign, smoothed_confidence = self.smooth_prediction_advanced(sign_label, raw_confidence)

            # Get the meaningful text
            sign_meaning = self.get_sign_meaning(smoothed_sign)

            return smoothed_sign, sign_meaning, smoothed_confidence
        except Exception as e:
            print(f"Error predicting sign: {e}")
            return None, None, 0.0

    def speak_text(self, text):
        # Add text to the TTS queue
        try:
            self.tts_queue.put_nowait(text)
        except queue.Full:
            pass  # Skip if queue is full

    def _tts_worker(self):
        """
        Worker thread for handling text-to-speech in a single thread
        """
        while not self.tts_stop_event.is_set():
            try:
                text = self.tts_queue.get(timeout=1)
                if text:
                    try:
                        self.tts_engine.say(text)
                        self.tts_engine.runAndWait()
                    except:
                        pass  # Ignore TTS errors
                    self.tts_queue.task_done()
            except queue.Empty:
                continue

    def process_frame(self, frame):
        """
        Process a single frame and return the annotated frame with sign meanings
        """
        current_time = time.time()

        # Detect sign in the current frame only if enough time has passed
        if current_time - self.last_prediction_time > self.prediction_cooldown:
            sign_label, sign_meaning, confidence = self.detect_sign(frame)
            if sign_label:  # Only update time if we got a prediction
                self.last_prediction_time = current_time
        else:
            # Use no prediction (to avoid showing stale data)
            sign_label, sign_meaning, confidence = None, None, 0.0

        # Process MediaPipe results for drawing
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        
        # Draw landmarks on the frame
        annotated_frame = frame.copy()
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    annotated_frame,
                    hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS
                )

        # Display sign info on frame if we have a reasonable confidence prediction
        if sign_meaning and confidence > 0.4:  # Lowered threshold for more responsive detection
            # Show the sign label
            cv2.putText(annotated_frame, f'Sign: {sign_label}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            # Show the meaningful interpretation (with potential line break for long text)
            meaning_text = f'Meaning: {sign_meaning}'
            if len(meaning_text) > 40:  # If text is too long, truncate with ellipsis
                meaning_text = meaning_text[:37] + "..."

            cv2.putText(annotated_frame, meaning_text, (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

            # Show confidence
            cv2.putText(annotated_frame, f'Conf: {confidence:.2f}', (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # If we have a reasonably confident prediction, speak it
        if sign_meaning and confidence > 0.55:  # Adjusted confidence threshold for speaking
            self.speak_text(sign_meaning)

        return annotated_frame

    def run_detection(self):
        """
        Run the enhanced real-time sign detection
        """
        if not self.is_trained:
            print("Model not loaded. Exiting.")
            return

        # Open camera
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Cannot open camera")
            return

        print("Starting enhanced real-time ASL sign detection. Press 'q' to quit.")
        print("Make sure to position your hands properly in the camera view.")

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Can't receive frame. Exiting ...")
                break

            # Process the frame
            processed_frame = self.process_frame(frame)

            # Display the frame
            cv2.imshow('Enhanced ASL Sign Meaning Detection', processed_frame)

            # Exit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Release resources
        cap.release()
        cv2.destroyAllWindows()

        # Stop TTS worker thread
        self.cleanup()

    def cleanup(self):
        """
        Clean up resources including stopping the TTS worker thread
        """
        if hasattr(self, 'tts_stop_event') and hasattr(self, 'tts_queue'):
            self.tts_stop_event.set()
            # Clear the queue
            try:
                while True:
                    self.tts_queue.get_nowait()
            except queue.Empty:
                pass
            # Wait a moment for the thread to finish processing
            self.tts_thread.join(timeout=2)


def main():
    """
    Main function to run the enhanced real-time ASL sign detection system
    """
    print("Enhanced ASL Real-Time Sign Meaning Recognition System")
    print("Loading trained model...")

    try:
        detector = EnhancedASLRealTimeSignDetector()
        detector.run_detection()
    except FileNotFoundError:
        print("Model not found. Please train the model first using enhanced_asl_training.py")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()