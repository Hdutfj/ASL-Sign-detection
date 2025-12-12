"""
Comprehensive Real-time ASL Sign Recognition System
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
import json
from datetime import datetime


class ComprehensiveASLRealTimeDetector:
    """
    Comprehensive real-time ASL sign detection system with improved accuracy and responsiveness
    """
    def __init__(self, model_path="models/comprehensive_asl_model.pkl"):
        self.processor = HandLandmarkProcessor()
        self.model = None
        self.scaler = None
        self.label_map = {}
        self.reverse_label_map = {}
        self.sign_meanings = {}
        self.is_trained = False
        self.model_type = 'rf'

        # Load the trained comprehensive model
        self.load_model(model_path)

        # Text to speech engine
        self.tts_engine = pyttsx3.init()
        self.setup_tts()

        # TTS queue for thread safety
        self.tts_queue = queue.Queue()
        self.tts_stop_event = threading.Event()
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

        # Initialize MediaPipe Hands for real-time detection
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.75,  # Increased for better detection
            min_tracking_confidence=0.7
        )

        # Buffer for temporal smoothing and prediction history
        self.prediction_buffer = deque(maxlen=7)  # Increased buffer size
        self.confidence_buffer = deque(maxlen=7)
        self.last_prediction_time = time.time()
        self.prediction_cooldown = 0.3  # Reduced for more responsive detection
        self.prediction_history = deque(maxlen=10)
        
        # Confidence thresholds
        self.min_confidence = 0.45  # Lowered slightly for more responsive detection
        self.min_average_confidence = 0.55  # For smoothed predictions
        
        # Text accumulation for phrases
        self.text_buffer = ""
        self.full_sentence_buffer = []
        self.last_gesture_time = time.time()
        self.gesture_cooldown = 1.0

        # Hand position tracking for stability
        self.hand_positions = deque(maxlen=5)
        self.position_stability_threshold = 0.05  # Threshold for position stability

    def setup_tts(self):
        """
        Configure text-to-speech engine
        """
        self.tts_engine.setProperty('rate', 160)  # Slightly faster speech
        self.tts_engine.setProperty('volume', 0.85)  # Volume level (0.0-1.0)
        # Try to set a more natural voice if available
        try:
            voices = self.tts_engine.getProperty('voices')
            for voice in voices:
                if "zira" in voice.name.lower() or "lisa" in voice.name.lower() or "james" in voice.name.lower():
                    self.tts_engine.setProperty('voice', voice.id)
                    break
        except:
            pass  # Use default voice if no specific voice found

    def load_model(self, filepath):
        """
        Load a trained comprehensive model from disk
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

            print(f"Comprehensive sign detection model loaded from {filepath}")
        except FileNotFoundError:
            print(f"Model file {filepath} not found. Please train the model first.")
            raise

    def extract_advanced_features(self, hand_landmarks):
        """
        Extract advanced features from hand landmarks (must match training features)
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
        
        # 7. Statistical features of landmark positions
        # Centroids of fingers
        finger_groups = [
            [1, 2, 3, 4],    # Thumb
            [5, 6, 7, 8],    # Index
            [9, 10, 11, 12], # Middle
            [13, 14, 15, 16],# Ring
            [17, 18, 19, 20] # Pinky
        ]
        
        for group in finger_groups:
            if all(idx < len(landmarks) for idx in group):
                group_centroid = np.mean([landmarks[idx] for idx in group], axis=0)
                features.extend(group_centroid)
        
        # 8. Variance of landmark positions
        features.append(np.var(landmarks[:, 0]))  # x variance
        features.append(np.var(landmarks[:, 1]))  # y variance
        features.append(np.var(landmarks[:, 2]))  # z variance
        
        # 9. Distances to centroid
        centroid = np.mean(landmarks, axis=0)
        for landmark in landmarks:
            dist = np.linalg.norm(landmark - centroid)
            features.append(dist)
        
        # Limit features to a reasonable size (pad or truncate)
        max_features = 2000
        if len(features) > max_features:
            features = features[:max_features]
        elif len(features) < max_features:
            features.extend([0.0] * (max_features - len(features)))
        
        return features

    def is_hand_stable(self, landmarks):
        """
        Check if the hand position is stable to reduce noise
        """
        if not landmarks:
            return False
            
        # Calculate centroid of hand
        hand_centroid = np.mean(landmarks, axis=0)
        self.hand_positions.append(hand_centroid)
        
        if len(self.hand_positions) < 2:
            return True  # Not enough data to determine stability
            
        # Calculate average distance between recent positions
        positions = list(self.hand_positions)
        avg_distance = 0
        for i in range(1, len(positions)):
            dist = np.linalg.norm(positions[i] - positions[i-1])
            avg_distance += dist
        avg_distance /= (len(positions) - 1)
        
        # Return True if positions are relatively stable
        return avg_distance < self.position_stability_threshold

    def smooth_prediction_advanced(self, gesture, confidence):
        """
        Advanced smoothing using gesture history and confidence
        """
        if gesture is not None and confidence > self.min_confidence:
            self.prediction_buffer.append(gesture)
            self.confidence_buffer.append(confidence)
        else:
            # Add None for this frame to maintain timing
            self.prediction_buffer.append(None)
            self.confidence_buffer.append(0.0)

        # Only process if we have enough valid predictions
        if len([g for g in self.prediction_buffer if g is not None]) >= 3:
            # Get valid predictions with their confidences
            valid_predictions = []
            valid_confidences = []
            for g, c in zip(self.prediction_buffer, self.confidence_buffer):
                if g is not None:
                    valid_predictions.append(g)
                    valid_confidences.append(c)
            
            if valid_predictions:
                # Count occurrences and weigh by confidence
                prediction_weights = {}
                for g, c in zip(valid_predictions, valid_confidences):
                    if g not in prediction_weights:
                        prediction_weights[g] = []
                    prediction_weights[g].append(c)
                
                # Calculate weighted confidence for each gesture
                weighted_confidences = {}
                for g, confs in prediction_weights.items():
                    weighted_confidences[g] = np.mean(confs)  # Could also use weighted average
                
                # Return gesture with highest weighted confidence
                best_gesture = max(weighted_confidences, key=weighted_confidences.get)
                best_confidence = weighted_confidences[best_gesture]
                
                # Only return if confidence is above threshold
                if best_confidence > self.min_average_confidence:
                    return best_gesture, best_confidence
        
        # If not enough data or low confidence, return original with original confidence
        return gesture, confidence

    def predict_sign(self, landmarks):
        """
        Predict the ASL sign from hand landmarks using advanced features
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        if len(landmarks) == 0:
            return None, 0.0

        # Only proceed if hand is stable to reduce noise
        if not self.is_hand_stable(landmarks):
            return None, 0.0

        # Extract advanced features
        features_vector = self.extract_advanced_features(landmarks)

        if len(features_vector) == 0:
            return None, 0.0

        # Scale features
        features_scaled = self.scaler.transform([features_vector])

        # Predict
        prediction = self.model.predict(features_scaled)[0]
        
        # Get confidence
        if hasattr(self.model, 'predict_proba'):
            prediction_probs = self.model.predict_proba(features_scaled)[0]
            confidence = np.max(prediction_probs)
        else:
            confidence = 0.7  # Default confidence for models without probability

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
        Detect ASL sign in the current frame with comprehensive processing
        """
        if not self.is_trained:
            return None, None, 0.0

        # Process frame with MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)

        if not results.multi_hand_landmarks:
            return None, None, 0.0

        # For now, process the first hand detected (could be enhanced for multiple hands)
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
        """
        Add text to the TTS queue (thread-safe)
        """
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

        # Detect sign in the current frame
        sign_label, sign_meaning, confidence = self.detect_sign(frame)
        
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
        if sign_meaning and confidence > self.min_confidence:
            # Show the sign label
            cv2.putText(annotated_frame, f'Sign: {sign_label}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            # Show the meaningful interpretation (with potential line break for long text)
            meaning_text = f'Meaning: {sign_meaning}'
            if len(meaning_text) > 45:  # If text is too long, truncate with ellipsis
                meaning_text = meaning_text[:42] + "..."

            cv2.putText(annotated_frame, meaning_text, (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

            # Show confidence
            cv2.putText(annotated_frame, f'Conf: {confidence:.2f}', (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            # Check if enough time has passed since last gesture for text accumulation
            if current_time - self.last_gesture_time > self.gesture_cooldown:
                # Add to text buffer
                self.text_buffer += sign_label + " "

                # Add to full sentence buffer for text conversion
                gesture_entry = {
                    'gesture': sign_label,
                    'meaning': sign_meaning,
                    'confidence': confidence,
                    'timestamp': current_time
                }
                self.full_sentence_buffer.append(gesture_entry)

                self.last_gesture_time = current_time

                # Speak the meaningful text if available, otherwise speak the gesture
                self.speak_text(sign_meaning)

        # Show accumulated character text
        cv2.putText(annotated_frame, f'Text: {self.text_buffer[-60:]}', (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # Show frame rate
        fps = 1.0 / (current_time - self.last_prediction_time + 1e-6)
        cv2.putText(annotated_frame, f'FPS: {fps:.1f}', (frame.shape[1] - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # Update prediction time
        self.last_prediction_time = current_time

        return annotated_frame

    def run_detection(self):
        """
        Run the comprehensive real-time sign detection
        """
        if not self.is_trained:
            print("Model not loaded. Exiting.")
            return

        # Open camera
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Cannot open camera")
            return

        print("Starting comprehensive real-time ASL sign detection. Press 'q' to quit.")
        print("Make sure to position your hands properly in the camera view.")
        print("For best results: good lighting, minimal background clutter, steady hands")

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Can't receive frame. Exiting ...")
                break

            # Process the frame
            processed_frame = self.process_frame(frame)

            # Display the frame
            cv2.imshow('Comprehensive ASL Sign Detection', processed_frame)

            # Exit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            # Clear the sentence buffer on 'c' key press
            elif cv2.waitKey(1) & 0xFF == ord('c'):
                self.full_sentence_buffer.clear()
                self.text_buffer = ""
                print("\nSentence buffer cleared!")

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
            if hasattr(self, 'tts_thread'):
                self.tts_thread.join(timeout=2)


def main():
    """
    Main function to run the comprehensive real-time ASL sign detection system
    """
    print("Comprehensive ASL Real-Time Sign Meaning Recognition System")
    print("Loading trained model...")

    try:
        detector = ComprehensiveASLRealTimeDetector()
        detector.run_detection()
    except FileNotFoundError:
        print("Model not found. Please train the model first using comprehensive_asl_training.py")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()