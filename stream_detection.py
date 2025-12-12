"""
Streaming system for real-time ASL gesture recognition.
This script uses a pre-trained model to detect ASL gestures from camera feed
and converts them to text and speech in real-time.
"""

import cv2
import numpy as np
import pickle
import os
import pyttsx3
import threading
import queue
import time
from collections import deque
from utils import HandLandmarkProcessor
from text_converter import TextConverter, LanguageProcessor


class ASLRealTimeDetector:
    """
    Real-time ASL gesture detection system using a pre-trained model
    """
    def __init__(self, model_path="models/asl_gesture_model.pkl"):
        self.processor = HandLandmarkProcessor()
        self.model = None
        self.label_map = {}
        self.reverse_label_map = {}
        self.is_trained = False

        # Load the trained model
        self.load_model(model_path)

        # Text to speech engine
        self.tts_engine = pyttsx3.init()
        self.setup_tts()

        # Initialize text conversion system
        self.text_converter = TextConverter()
        self.language_processor = LanguageProcessor()

        # Buffer for temporal smoothing
        self.gesture_buffer = deque(maxlen=5)  # Store last 5 predictions
        self.text_buffer = ""
        self.full_sentence_buffer = []  # Store gesture sequence for text conversion
        self.last_gesture_time = time.time()
        self.gesture_cooldown = 1.0  # 1 second cooldown between gestures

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
            # Load text meanings if they exist (to maintain compatibility with older models)
            # Also check for 'meaning_map' key used in the new training system
            self.text_meanings = model_data.get('text_meanings', model_data.get('meaning_map', {}))
            self.is_trained = model_data['is_trained']

            print(f"Detection model loaded from {filepath}")
        except FileNotFoundError:
            print(f"Model file {filepath} not found. Please train the model first.")
            print("Run python train_model.py to create the model.")
            raise

    def smooth_prediction(self, gesture):
        """
        Smooth gesture predictions over time to reduce noise
        """
        if gesture is not None:
            self.gesture_buffer.append(gesture)
        
        # Simple majority vote among recent predictions
        if len(self.gesture_buffer) == self.gesture_buffer.maxlen:
            # Count occurrences of each gesture
            unique_gestures = list(set([g for g in self.gesture_buffer if g is not None]))
            if unique_gestures:
                gesture_counts = {g: list(self.gesture_buffer).count(g) for g in unique_gestures}
                
                # Return the most frequent gesture
                return max(gesture_counts, key=gesture_counts.get)
        elif len([g for g in self.gesture_buffer if g is not None]) > 0:
            # If we have some valid gestures in buffer but not enough for full smoothing
            valid_gestures = [g for g in self.gesture_buffer if g is not None]
            if valid_gestures:
                return max(set(valid_gestures), key=valid_gestures.count)
        
        return gesture

    def predict_gesture(self, landmarks):
        """
        Predict the gesture from hand landmarks
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        if len(landmarks) == 0:
            return None, None, 0.0

        # Normalize landmarks
        normalized_landmarks = self.processor.normalize_landmarks(landmarks)

        # Extract features
        features_vector = self.processor.extract_features(normalized_landmarks)

        # Predict
        prediction = self.model.predict([features_vector])[0]
        confidence = max(self.model.predict_proba([features_vector])[0])

        gesture_name = self.reverse_label_map[prediction]

        # Get the meaningful text for this gesture if available
        meaningful_text = self.text_meanings.get(prediction, gesture_name)

        return gesture_name, meaningful_text, confidence

    def detect_gesture(self, frame):
        """
        Detect gesture in the current frame
        """
        if not self.is_trained:
            return None, None, 0.0

        # Extract hand landmarks
        hand_landmarks_list = self.processor.get_hand_landmarks(frame)

        if len(hand_landmarks_list) == 0:
            return None, None, 0.0

        # For now, process the first hand detected
        hand_landmarks = hand_landmarks_list[0]

        # Predict gesture
        try:
            gesture_name, meaningful_text, confidence = self.predict_gesture(hand_landmarks)

            # Apply smoothing
            smoothed_gesture = self.smooth_prediction(gesture_name)

            return smoothed_gesture, meaningful_text, confidence
        except Exception as e:
            print(f"Error predicting gesture: {e}")
            return None, None, 0.0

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
        gesture, meaningful_text, confidence = self.detect_gesture(frame)

        # Draw landmarks on the frame
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.processor.hands.process(image_rgb)
        annotated_frame = self.processor.draw_landmarks_on_image(frame.copy(), results)

        # Display gesture info on frame
        if gesture and confidence > 0.6:  # Only show if confidence is high enough
            current_time = time.time()

            # Check if enough time has passed since last gesture
            if current_time - self.last_gesture_time > self.gesture_cooldown:
                # Add to character buffer
                self.text_buffer += gesture + " "

                # Add to full sentence buffer for text conversion
                gesture_entry = {
                    'gesture': gesture,
                    'confidence': confidence,
                    'timestamp': current_time
                }
                self.full_sentence_buffer.append(gesture_entry)

                # Add meaningful text if available and different from gesture
                if meaningful_text and meaningful_text != gesture:
                    # No need to add to buffer since the text_converter handles phrase detection
                    pass

                self.last_gesture_time = current_time

                # Speak the meaningful text if available, otherwise speak the gesture
                if meaningful_text and meaningful_text != gesture:
                    self.speak_text(meaningful_text)
                else:
                    self.speak_text(gesture)

        # Handle gesture sequence conversion if there's a pause
        current_time = time.time()
        if (self.full_sentence_buffer and
            current_time - self.last_gesture_time > 2.0):  # 2-second pause to trigger conversion
            try:
                # Try to detect phrases first from the sequence
                phrase_text = self.text_converter.detect_phrase_from_sequence(self.full_sentence_buffer)
                enhanced_text = self.language_processor.enhance_text_fluency(phrase_text)

                if enhanced_text.strip():
                    print(f"\nConverted text: {enhanced_text}")
                    self.text_converter.speak_text(enhanced_text)
                    # Clear the buffer after successful conversion
                    self.full_sentence_buffer.clear()
            except Exception as e:
                print(f"Error converting gesture sequence to text: {e}")

        # Show gesture and confidence on the frame
        if gesture:
            cv2.putText(annotated_frame, f'Gesture: {gesture}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(annotated_frame, f'Conf: {confidence:.2f}', (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Show accumulated text
        cv2.putText(annotated_frame, f'Text: {self.text_buffer[-50:]}', (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Show converted meaningful text if available
        if self.full_sentence_buffer:
            try:
                # Use phrase detection for real-time display
                current_meaningful_text = self.text_converter.detect_phrase_from_sequence(self.full_sentence_buffer)
                if current_meaningful_text.strip():
                    cv2.putText(annotated_frame, f'Phrase: {current_meaningful_text}', (10, 140),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2, cv2.LINE_AA)
            except:
                pass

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
        print("Make sure to position your hands properly in the camera view.")
        
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Can't receive frame. Exiting ...")
                break

            # Process the frame
            processed_frame = self.process_frame(frame)

            # Display the frame
            cv2.imshow('ASL Real-Time Detection', processed_frame)

            # Get key press
            key = cv2.waitKey(1) & 0xFF

            # Exit on 'q' key press
            if key == ord('q'):
                break
            # Clear the sentence buffer on 'c' key press
            elif key == ord('c'):
                self.full_sentence_buffer.clear()
                self.text_buffer = ""
                print("\nSentence buffer cleared!")
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()


def main():
    """
    Main function to run the real-time ASL detection system
    """
    print("ASL Real-Time Gesture Recognition System")
    print("Loading trained model...")
    
    try:
        detector = ASLRealTimeDetector()
        detector.run_detection()
    except FileNotFoundError:
        print("Model not found. Please train the model first using train_model.py")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()