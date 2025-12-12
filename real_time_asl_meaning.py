"""
Real-time ASL Sign Recognition System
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


class ASLRealTimeSignDetector:
    """
    Real-time ASL sign detection system that recognizes complete signs and displays their meanings
    """
    def __init__(self, model_path="models/asl_sign_meaning_model.pkl"):
        self.processor = HandLandmarkProcessor()
        self.model = None
        self.label_map = {}
        self.reverse_label_map = {}
        self.sign_meanings = {}  # Map sign labels to their actual meanings
        self.is_trained = False

        # Load the trained model
        self.load_model(model_path)

        # Text to speech engine
        self.tts_engine = pyttsx3.init()
        self.setup_tts()

        # TTS queue for thread safety
        self.tts_queue = queue.Queue()
        self.tts_stop_event = threading.Event()
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

        # Additional meaningful phrases not in training data
        self.meaning_map = {
            'hello': 'Hello!',
            'goodbye': 'Goodbye!',
            'thank_you': 'Thank you.',
            'please': 'Please.',
            'yes': 'Yes.',
            'no': 'No.',
            'sorry': 'Sorry.',
            'help': 'Help!',
            'stop': 'Stop.',
            'i_love_you': 'I love you.',
            'you_are_welcome': 'You are welcome.',
            'how_are_you': 'How are you?',
            'good_morning': 'Good morning!',
            'good_night': 'Good night.',
            'please_wait': 'Please wait.',
            'excuse_me': 'Excuse me.',
            'good_luck': 'Good luck.',
            'congratulations': 'Congratulations!',
            'nice_to_meet_you': 'Nice to meet you.',
            'a': 'A',  # Individual letters
            'b': 'B',
            'c': 'C',
            'd': 'D',
            'e': 'E',
            'f': 'F',
            'g': 'G',
            'h': 'H',
            'i': 'I',
            'j': 'J',
            'k': 'K',
            'l': 'L',
            'm': 'M',
            'n': 'N',
            'o': 'O',
            'p': 'P',
            'q': 'Q',
            'r': 'R',
            's': 'S',
            't': 'T',
            'u': 'U',
            'v': 'V',
            'w': 'W',
            'x': 'X',
            'y': 'Y',
            'z': 'Z',
        }

        # Buffer for temporal smoothing
        self.gesture_buffer = deque(maxlen=3)  # Store last 3 predictions
        self.last_prediction_time = time.time()
        self.prediction_cooldown = 0.5  # 0.5 second cooldown between predictions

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
            self.sign_meanings = model_data.get('text_meanings', {})
            self.is_trained = model_data['is_trained']

            print(f"Sign detection model loaded from {filepath}")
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

    def predict_sign(self, landmarks):
        """
        Predict the ASL sign from hand landmarks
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

        sign_label = self.reverse_label_map[prediction]

        return sign_label, confidence

    def get_sign_meaning(self, sign_label):
        """
        Get the meaningful text for a sign label
        """
        # First, check if it's in the loaded model's meanings
        for idx, label in self.reverse_label_map.items():
            if label == sign_label:
                meaning = self.sign_meanings.get(idx)
                if meaning:
                    return meaning
        
        # If not found in loaded meanings, use the default mapping
        meaning = self.meaning_map.get(sign_label.lower(), sign_label)
        return meaning

    def detect_sign(self, frame):
        """
        Detect ASL sign in the current frame
        """
        if not self.is_trained:
            return None, None, 0.0

        # Extract hand landmarks
        hand_landmarks_list = self.processor.get_hand_landmarks(frame)

        if len(hand_landmarks_list) == 0:
            return None, None, 0.0

        # For now, process the first hand detected
        hand_landmarks = hand_landmarks_list[0]

        # Predict sign
        try:
            sign_label, confidence = self.predict_sign(hand_landmarks)

            # Apply smoothing
            smoothed_sign = self.smooth_prediction(sign_label)
            
            # Get the meaningful text
            sign_meaning = self.get_sign_meaning(smoothed_sign)

            return smoothed_sign, sign_meaning, confidence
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
            self.last_prediction_time = current_time
        else:
            # Use the previous prediction
            sign_label, sign_meaning, confidence = None, None, 0.0

        # Draw landmarks on the frame
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.processor.hands.process(image_rgb)
        annotated_frame = self.processor.draw_landmarks_on_image(frame.copy(), results)

        # Display sign info on frame if we have a high confidence prediction
        if sign_meaning and confidence > 0.5:  # Lowered threshold to show more predictions
            # Show the sign label
            cv2.putText(annotated_frame, f'Sign: {sign_label}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            # Show the meaningful interpretation (with potential line break for long text)
            meaning_text = f'Meaning: {sign_meaning}'
            if len(meaning_text) > 35:  # If text is too long, truncate with ellipsis
                meaning_text = meaning_text[:32] + "..."

            cv2.putText(annotated_frame, meaning_text, (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

            # Show confidence
            cv2.putText(annotated_frame, f'Conf: {confidence:.2f}', (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # If we have a high confidence prediction, speak it
        if sign_meaning and confidence > 0.75:  # Adjusted confidence threshold for speaking
            self.speak_text(sign_meaning)

        return annotated_frame

    def run_detection(self):
        """
        Run the real-time sign detection
        """
        if not self.is_trained:
            print("Model not loaded. Exiting.")
            return

        # Open camera
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Cannot open camera")
            return

        print("Starting real-time ASL sign detection. Press 'q' to quit.")
        print("Make sure to position your hands properly in the camera view.")

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Can't receive frame. Exiting ...")
                break

            # Process the frame
            processed_frame = self.process_frame(frame)

            # Display the frame
            cv2.imshow('ASL Sign Meaning Detection', processed_frame)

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
    Main function to run the real-time ASL sign detection system
    """
    print("ASL Real-Time Sign Meaning Recognition System")
    print("Loading trained model...")

    try:
        detector = ASLRealTimeSignDetector()
        detector.run_detection()
    except FileNotFoundError:
        print("Model not found. Please train the model first using train_model.py")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()