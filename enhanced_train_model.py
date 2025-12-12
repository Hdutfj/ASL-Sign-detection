"""
Enhanced ASL gesture training system that supports training on meaningful phrases.
This script allows for training on both individual letters and meaningful ASL phrases.
"""
import cv2
import numpy as np
import os
import json
from utils import HandLandmarkProcessor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from collections import deque
import pyttsx3
import threading
import queue
import time
import yaml
from text_converter import TextConverter, LanguageProcessor


class EnhancedASLGesturesTrainer:
    """
    Enhanced trainer that can handle both individual letters and meaningful ASL phrases
    """
    def __init__(self):
        self.processor = HandLandmarkProcessor()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_map = {}
        self.reverse_label_map = {}
        self.text_meanings = {}  # Map gesture labels to their meaningful text
        self.is_trained = False
        
        # Define common ASL phrases and their meanings
        self.phrase_meanings = {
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
            'nice_to_meet_you': 'Nice to meet you.'
        }

    def collect_training_data_from_camera(self, gesture_label, num_samples=100):
        """
        Collect training data directly from camera for a specific gesture
        """
        print(f"Collecting {num_samples} samples for gesture: {gesture_label}")
        print("Position your hand in the gesture and press SPACE to capture, 'q' to quit")

        cap = cv2.VideoCapture(0)
        features = []
        labels = []
        sample_count = 0

        while sample_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            # Show instructions on frame
            cv2.putText(frame, f"Gesture: {gesture_label} - Collecting {sample_count}/{num_samples}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Press SPACE to capture, 'q' to quit", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2, cv2.LINE_AA)

            # Extract hand landmarks
            hand_landmarks_list = self.processor.get_hand_landmarks(frame)

            # Draw landmarks if found
            if hand_landmarks_list:
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.processor.hands.process(image_rgb)
                frame = self.processor.draw_landmarks_on_image(frame, results)

            cv2.imshow('Collecting Data', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space to capture
                if hand_landmarks_list:
                    for hand_landmarks in hand_landmarks_list:
                        # Normalize landmarks
                        normalized_landmarks = self.processor.normalize_landmarks(hand_landmarks)
                        # Extract features
                        features_vector = self.processor.extract_features(normalized_landmarks)
                        if len(features_vector) > 0:
                            # Get label index
                            if gesture_label not in self.label_map:
                                idx = len(self.label_map)
                                self.label_map[gesture_label] = idx
                                self.reverse_label_map[idx] = gesture_label
                                # Set text meaning
                                if gesture_label in self.phrase_meanings:
                                    self.text_meanings[idx] = self.phrase_meanings[gesture_label]
                                else:
                                    self.text_meanings[idx] = gesture_label
                            
                            label_idx = self.label_map[gesture_label]
                            features.append(features_vector)
                            labels.append(label_idx)
                            sample_count += 1
                            print(f"Captured sample {sample_count}/{num_samples}")
                else:
                    print("No hand detected. Please position your hand in the frame.")
            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        
        return np.array(features, dtype=object), np.array(labels)

    def load_training_data(self, data_dir="data/asl"):
        """
        Load training data from the YOLO format dataset
        Expected structure: data_dir/{train|valid|test}/images/*.jpg and data_dir/{train|valid|test}/labels/*.txt
        """
        features = []
        labels = []

        # Read class names from data.yaml
        yaml_path = os.path.join(data_dir, "data.yaml")
        if os.path.exists(yaml_path):
            with open(yaml_path, 'r') as f:
                yaml_data = yaml.safe_load(f)
                class_names = yaml_data.get('names', [])
        else:
            # Default ASL alphabet
            class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
                          'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

        print(f"Using {len(class_names)} classes: {class_names}")

        # Create label mappings
        for idx, class_name in enumerate(class_names):
            self.label_map[class_name] = idx
            self.reverse_label_map[idx] = class_name
            
            # Set text meaning - if it's a predefined phrase, use phrase meaning; if it's a letter, use the letter itself
            if class_name in self.phrase_meanings:
                self.text_meanings[idx] = self.phrase_meanings[class_name]
            else:
                # For individual letters, store the letter itself
                self.text_meanings[idx] = class_name

        # Process train, valid, test directories
        for split in ['train', 'valid', 'test']:
            split_images_dir = os.path.join(data_dir, split, 'images')
            split_labels_dir = os.path.join(data_dir, split, 'labels')

            if not os.path.exists(split_images_dir) or not os.path.exists(split_labels_dir):
                print(f"Skipping {split} - directories not found")
                continue

            print(f"Processing {split} dataset...")

            image_files = [f for f in os.listdir(split_images_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

            print(f"Found {len(image_files)} images in {split}")

            for img_file in image_files:
                # Get the corresponding label file
                label_file = img_file.rsplit('.', 1)[0] + '.txt'
                img_path = os.path.join(split_images_dir, img_file)
                label_path = os.path.join(split_labels_dir, label_file)

                if not os.path.exists(label_path):
                    continue  # Skip if no corresponding label file

                image = cv2.imread(img_path)
                if image is None:
                    continue

                # Extract hand landmarks
                hand_landmarks_list = self.processor.get_hand_landmarks(image)

                # Process each hand detected in the image
                for hand_landmarks in hand_landmarks_list:
                    # Normalize landmarks
                    normalized_landmarks = self.processor.normalize_landmarks(hand_landmarks)

                    # Extract features
                    features_vector = self.processor.extract_features(normalized_landmarks)

                    if len(features_vector) > 0:
                        # For YOLO format, we get the class from the label file
                        class_id = self.read_yolo_class(label_path)
                        if class_id is not None and class_id < len(class_names):
                            features.append(features_vector)
                            labels.append(class_id)

        print(f"Loaded {len(features)} training samples")
        return np.array(features, dtype=object), np.array(labels)

    def read_yolo_class(self, label_path):
        """
        Read the class ID from a YOLO format label file
        """
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
                if lines:
                    # First number in first line is the class ID
                    parts = lines[0].strip().split()
                    if parts:
                        return int(float(parts[0]))  # Convert to int (in case it's stored as float)
        except Exception as e:
            print(f"Error reading label file {label_path}: {e}")
        return None

    def train_model(self, X, y):
        """
        Train the gesture recognition model
        """
        if len(X) == 0:
            raise ValueError("No training data available")

        print(f"Training model with {len(X)} samples...")

        # Split data into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train the model
        self.model.fit(X_train.tolist(), y_train)

        # Validate the model
        y_pred = self.model.predict(X_val.tolist())
        accuracy = accuracy_score(y_val, y_pred)

        print(f"Model trained with validation accuracy: {accuracy:.2f}")

        # Generate detailed classification report
        target_names = [self.reverse_label_map[i] for i in sorted(self.reverse_label_map.keys())]
        print("\nDetailed Classification Report:")
        print(classification_report(y_val, y_pred, target_names=target_names))

        # Mark as trained
        self.is_trained = True

        return accuracy

    def predict_gesture(self, landmarks):
        """
        Predict the gesture from hand landmarks
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        if len(landmarks) == 0:
            return None

        # Normalize landmarks
        normalized_landmarks = self.processor.normalize_landmarks(landmarks)

        # Extract features
        features_vector = self.processor.extract_features(normalized_landmarks)

        # Predict
        prediction = self.model.predict([features_vector])[0]
        confidence = max(self.model.predict_proba([features_vector])[0])

        gesture_name = self.reverse_label_map[prediction]
        
        # Get the meaningful text for this gesture
        meaningful_text = self.text_meanings.get(prediction, gesture_name)

        return gesture_name, meaningful_text, confidence

    def get_meaningful_text(self, gesture_label):
        """
        Get the meaningful text for a gesture label
        """
        label_idx = self.label_map.get(gesture_label)
        if label_idx is not None:
            return self.text_meanings.get(label_idx, gesture_label)
        return gesture_label

    def save_model(self, filepath):
        """
        Save the trained model to disk
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        model_data = {
            'model': self.model,
            'label_map': self.label_map,
            'reverse_label_map': self.reverse_label_map,
            'text_meanings': self.text_meanings,
            'is_trained': self.is_trained
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a trained model from disk
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.label_map = model_data['label_map']
        self.reverse_label_map = model_data['reverse_label_map']
        # Load text meanings if they exist (to maintain compatibility with older models)
        self.text_meanings = model_data.get('text_meanings', {})
        self.is_trained = model_data['is_trained']

        print(f"Model loaded from {filepath}")


class EnhancedASLStreamingSystem:
    """
    Enhanced real-time ASL gesture detection system using the trained model
    """
    def __init__(self, model_path="models/asl_gesture_model.pkl"):
        self.processor = HandLandmarkProcessor()
        self.trainer = EnhancedASLGesturesTrainer()
        self.trainer.load_model(model_path)

        # Text to speech engine
        self.tts_engine = pyttsx3.init()
        self.setup_tts()

        # Initialize text conversion system
        self.text_converter = TextConverter()
        self.language_processor = LanguageProcessor()

        # Buffer for temporal smoothing
        self.gesture_buffer = deque(maxlen=5)  # Store last 5 predictions
        self.text_buffer = ""  # Character buffer
        self.meaningful_text_buffer = ""  # Meaning buffer
        self.full_sentence_buffer = []  # Store gesture sequence for text conversion
        self.last_gesture_time = time.time()
        self.gesture_cooldown = 1.0  # 1 second cooldown between gestures

    def setup_tts(self):
        """
        Configure text-to-speech engine
        """
        self.tts_engine.setProperty('rate', 150)  # Speed of speech
        self.tts_engine.setProperty('volume', 0.9)  # Volume level (0.0-1.0)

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

    def detect_gesture(self, frame):
        """
        Detect gesture in the current frame
        """
        if not self.trainer.is_trained:
            return None, None, 0.0

        # Extract hand landmarks
        hand_landmarks_list = self.processor.get_hand_landmarks(frame)

        if len(hand_landmarks_list) == 0:
            return None, None, 0.0

        # For now, process the first hand detected
        hand_landmarks = hand_landmarks_list[0]

        # Predict gesture
        try:
            gesture_name, meaningful_text, confidence = self.trainer.predict_gesture(hand_landmarks)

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
                    if meaningful_text not in self.meaningful_text_buffer:
                        self.meaningful_text_buffer += meaningful_text + " "
                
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

        # Show accumulated character text
        cv2.putText(annotated_frame, f'Text: {self.text_buffer[-50:]}', (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Show meaningful text if available
        if self.meaningful_text_buffer:
            cv2.putText(annotated_frame, f'Meaning: {self.meaningful_text_buffer[-50:]}', (10, 140),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2, cv2.LINE_AA)

        # Show converted meaningful text if available
        if self.full_sentence_buffer:
            try:
                # Use phrase detection for real-time display
                current_meaningful_text = self.text_converter.detect_phrase_from_sequence(self.full_sentence_buffer)
                if current_meaningful_text.strip():
                    cv2.putText(annotated_frame, f'Phrase: {current_meaningful_text}', (10, 170),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2, cv2.LINE_AA)
            except:
                pass

        return annotated_frame

    def run_detection(self):
        """
        Run the real-time gesture detection
        """
        if not self.trainer.is_trained:
            print("Model not loaded. Exiting.")
            return

        # Open camera
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Cannot open camera")
            return

        print("Starting enhanced real-time ASL gesture detection. Press 'q' to quit.")
        print("Make sure to position your hands properly in the camera view.")

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Can't receive frame. Exiting ...")
                break

            # Process the frame
            processed_frame = self.process_frame(frame)

            # Display the frame
            cv2.imshow('Enhanced ASL Detection', processed_frame)

            # Get key press
            key = cv2.waitKey(1) & 0xFF

            # Exit on 'q' key press
            if key == ord('q'):
                break
            # Clear the sentence buffer on 'c' key press
            elif key == ord('c'):
                self.full_sentence_buffer.clear()
                self.text_buffer = ""
                self.meaningful_text_buffer = ""
                print("\nSentence buffer cleared!")

        # Release resources
        cap.release()
        cv2.destroyAllWindows()


def main():
    print("Enhanced ASL Gesture Recognition Training and Streaming System")
    print("Choose mode:")
    print("1. Train model (collect from camera)")
    print("2. Train model (load from existing data)")
    print("3. Run streaming detection only")
    print("4. Train then run streaming")
    
    choice = input("Enter your choice (1/2/3/4): ").strip()

    if choice in ['1', '2', '4']:
        trainer = EnhancedASLGesturesTrainer()
        
        if choice == '1':
            # Collect data from camera for specific gestures
            print("Available predefined phrases:")
            for phrase in trainer.phrase_meanings.keys():
                print(f"  - {phrase}")
            
            gesture_to_collect = input("Enter gesture name to collect data for: ").strip()
            if not gesture_to_collect:
                print("No gesture specified, exiting.")
                return
                
            print(f"Collecting data for gesture: {gesture_to_collect}")
            X, y = trainer.collect_training_data_from_camera(gesture_to_collect, num_samples=50)
            
            if len(X) > 0:
                accuracy = trainer.train_model(X, y)
                os.makedirs("models", exist_ok=True)
                trainer.save_model("models/enhanced_asl_gesture_model.pkl")
                print("Enhanced training complete!")
            else:
                print("No data collected, exiting.")
                return
        else:  # choice is '2' or '4'
            # Load training data from existing dataset
            data_dir = "data/asl"
            os.makedirs(data_dir, exist_ok=True)

            if not os.path.exists(data_dir) or not any(os.scandir(data_dir)):
                print(f"No training data found in {data_dir}")
                print("Please add gesture data in the format: data/asl/gesture_name/image_files")

                # Create sample data structure with both individual letters and meaningful phrases
                print("Creating sample data structure for both individual letters and meaningful phrases...")
                
                # Sample ASL letters and phrases
                sample_letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
                                 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
                sample_phrases = ["hello", "thank_you", "yes", "no", "please", "sorry", "help", 
                                 "stop", "i_love_you", "you_are_welcome", "how_are_you", "good_morning"]

                # Create directories for letters and phrases
                for gesture in sample_letters + sample_phrases:
                    gesture_dir = os.path.join(data_dir, gesture)
                    os.makedirs(gesture_dir, exist_ok=True)

                print(f"Created directories for {len(sample_letters)} letters and {len(sample_phrases)} phrases")
                print("(Add your training images to these directories)")
                print("For training on meaningful phrases, you can collect or create image datasets for each gesture class")

            # Load training data
            X, y = trainer.load_training_data(data_dir)

            if len(X) > 0:
                # Train the model
                accuracy = trainer.train_model(X, y)

                # Save the trained model
                os.makedirs("models", exist_ok=True)
                trainer.save_model("models/enhanced_asl_gesture_model.pkl")
                print("Enhanced training complete!")
            else:
                print("No training data found - exiting.")
                return

    if choice in ['3', '4']:
        # Run the enhanced streaming system
        print("\nStarting enhanced streaming detection...")
        streaming_system = EnhancedASLStreamingSystem()
        streaming_system.run_detection()


if __name__ == "__main__":
    main()