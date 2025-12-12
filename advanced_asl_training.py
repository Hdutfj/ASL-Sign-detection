"""
Advanced ASL Training with Neural Network Model
"""
import cv2
import numpy as np
import os
import pickle
import sys
import argparse
from utils import HandLandmarkProcessor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import mediapipe as mp
from collections import Counter
import joblib


class AdvancedASLTrainer:
    """
    Advanced trainer with neural network architecture for better ASL sign recognition
    """
    def __init__(self, model_type='nn'):
        self.processor = HandLandmarkProcessor()
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.model = None
        self.is_trained = False
        
        # Initialize model based on type
        if model_type == 'nn':
            self.model = self.build_neural_network()
        elif model_type == 'rf':
            self.model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=15, min_samples_split=5)
        elif model_type == 'svm':
            self.model = SVC(kernel='rbf', probability=True, C=1.0, gamma='scale')
        elif model_type == 'mlp':
            self.model = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500, random_state=42)
        else:
            self.model = self.build_neural_network()
        
        self.label_map = {}
        self.reverse_label_map = {}
        self.meaning_map = {}
        
        # Comprehensive ASL sign meanings
        self.predefined_meanings = {
            # Basic alphabet
            'a': 'A', 'b': 'B', 'c': 'C', 'd': 'D', 'e': 'E',
            'f': 'F', 'g': 'G', 'h': 'H', 'i': 'I', 'j': 'J',
            'k': 'K', 'l': 'L', 'm': 'M', 'n': 'N', 'o': 'O',
            'p': 'P', 'q': 'Q', 'r': 'R', 's': 'S', 't': 'T',
            'u': 'U', 'v': 'V', 'w': 'W', 'x': 'X', 'y': 'Y', 'z': 'Z',
            'thumb_up': 'This is a thumbs up sign meaning good job or approval!',
            'peace': 'This is a peace sign meaning peace or victory!',
            'okay': 'This is an okay sign meaning everything is fine!',
            'rock': 'This is a rock sign meaning awesome or metal!',
            'fist': 'This is a fist sign, often used to represent strength or unity!',
            'wave': 'This is a waving gesture, used for greeting or saying goodbye!',
            'clap': 'This is a clapping gesture, used to show appreciation!',
            # Common greetings
            'hello': 'Hello!',
            'hi': 'Hi!',
            'goodbye': 'Goodbye!',
            'bye': 'Bye!',
            'good_morning': 'Good morning!',
            'good_afternoon': 'Good afternoon!',
            'good_evening': 'Good evening!',
            'good_night': 'Good night!',
            'nice_to_meet_you': 'Nice to meet you.',
            'how_are_you': 'How are you?',
            'how_do_you_do': 'How do you do?',
            # Common expressions
            'yes': 'Yes.',
            'no': 'No.',
            'okay': 'Okay.',
            'please': 'Please.',
            'thank_you': 'Thank you.',
            'you_are_welcome': 'You are welcome.',
            'sorry': 'Sorry.',
            'excuse_me': 'Excuse me.',
            'help': 'Help!',
            'stop': 'Stop.',
            'wait': 'Wait.',
            'please_wait': 'Please wait.',
            'all_done': 'All done.',
            # Emotions
            'happy': 'Happy.',
            'sad': 'Sad.',
            'angry': 'Angry.',
            'excited': 'Excited.',
            'tired': 'Tired.',
            'bored': 'Bored.',
            'confused': 'Confused.',
            'surprised': 'Surprised.',
            'love': 'Love.',
            'hate': 'Hate.',
            'like': 'Like.',
            'dislike': 'Dislike.',
            # Personal pronouns
            'i': 'I.',
            'me': 'Me.',
            'my': 'My.',
            'you': 'You.',
            'your': 'Your.',
            'he': 'He.',
            'she': 'She.',
            'it': 'It.',
            'we': 'We.',
            'us': 'Us.',
            'they': 'They.',
            'them': 'Them.',
            'our': 'Our.',
            'their': 'Their.',
        }

    def build_neural_network(self):
        """
        Build a neural network model for ASL sign recognition
        """
        model = keras.Sequential([
            layers.Dense(512, activation='relu', input_shape=(2000,)),  # Will be dynamically set based on features
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dense(len(self.predefined_meanings), activation='softmax')  # Will be set dynamically
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model

    def extract_enhanced_features(self, hand_landmarks):
        """
        Extract enhanced features from hand landmarks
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
        
        # Limit features to a reasonable size (pad or truncate)
        max_features = 2000
        if len(features) > max_features:
            features = features[:max_features]
        elif len(features) < max_features:
            features.extend([0.0] * (max_features - len(features)))
        
        return features

    def collect_training_data_from_camera(self, sign_label, num_samples=100):
        """
        Collect training data directly from camera for a specific ASL sign
        """
        print(f"Collecting {num_samples} samples for ASL sign: {sign_label}")
        if sign_label in self.predefined_meanings:
            print(f"This sign means: {self.predefined_meanings[sign_label]}")
        print("Position your hand in the sign and press SPACE to capture, 'q' to quit")

        cap = cv2.VideoCapture(0)
        features = []
        labels = []
        sample_count = 0

        # Initialize MediaPipe Hands for this session
        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )

        while sample_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            # Show instructions on frame
            cv2.putText(frame, f"Sign: {sign_label} - Collecting {sample_count}/{num_samples}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Press SPACE to capture, 'q' to quit", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2, cv2.LINE_AA)

            # Process frame with MediaPipe
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)

            # Draw landmarks if found
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks on the frame
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp.solutions.hands.HAND_CONNECTIONS
                    )

                    # Extract landmark coordinates
                    hand_landmarks_list = []
                    for landmark in hand_landmarks.landmark:
                        hand_landmarks_list.append([landmark.x, landmark.y, landmark.z])

                    # Process landmarks for feature extraction
                    features_vector = self.extract_enhanced_features(hand_landmarks_list)
                    
                    if len(features_vector) > 0:
                        # Get label index
                        if sign_label not in self.label_map:
                            idx = len(self.label_map)
                            self.label_map[sign_label] = idx
                            self.reverse_label_map[idx] = sign_label
                            # Set meaning for this sign
                            self.meaning_map[idx] = self.predefined_meanings.get(sign_label, sign_label)

                        label_idx = self.label_map[sign_label]
                        features.append(features_vector)
                        labels.append(label_idx)
                        sample_count += 1
                        print(f"Captured sample {sample_count}/{num_samples}")
                    else:
                        print("Could not extract features from landmarks, try repositioning your hand.")
            else:
                print("No hand detected. Please position your hand in the frame.")

            cv2.imshow('Collecting ASL Sign Data', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space to capture (but we're capturing continuously while hand is detected)
                continue  # The capture happens in the above if block when hand is detected
            elif key == ord('q'):
                break

        # Release resources
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

        return np.array(features, dtype=np.float32), np.array(labels)

    def train_model(self, X, y):
        """
        Train the advanced ASL sign recognition model
        """
        if len(X) == 0:
            raise ValueError("No training data available")

        print(f"Training advanced model with {len(X)} samples...")

        # Convert to numpy arrays
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)

        # Determine the actual number of classes
        n_classes = len(np.unique(y))
        
        # Update the neural network architecture based on actual classes
        if self.model_type == 'nn':
            # Rebuild the model with correct output shape
            self.model = keras.Sequential([
                layers.Dense(512, activation='relu', input_shape=(X.shape[1],)),
                layers.Dropout(0.3),
                layers.Dense(256, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(128, activation='relu'),
                layers.Dropout(0.2),
                layers.Dense(64, activation='relu'),
                layers.Dense(n_classes, activation='softmax')
            ])
            
            self.model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )

        # Split data into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        if self.model_type == 'nn':
            # Train the neural network
            history = self.model.fit(
                X_train_scaled, y_train,
                validation_data=(X_val_scaled, y_val),
                epochs=50,
                batch_size=32,
                verbose=1
            )
            
            # Evaluate the model
            val_loss, val_accuracy = self.model.evaluate(X_val_scaled, y_val, verbose=0)
            print(f"Advanced neural network model trained with validation accuracy: {val_accuracy:.2f}")
        else:
            # Train traditional ML model
            self.model.fit(X_train_scaled, y_train)

            # Validate the model
            y_pred = self.model.predict(X_val_scaled)
            accuracy = accuracy_score(y_val, y_pred)

            print(f"Advanced model trained with validation accuracy: {accuracy:.2f}")

            # Generate detailed classification report
            if len(np.unique(y)) > 1:  # Only show classification report if we have multiple classes
                target_names = [self.reverse_label_map[i] for i in sorted(self.reverse_label_map.keys())]
                print("\nDetailed Classification Report:")
                print(classification_report(y_val, y_pred, target_names=target_names))

        # Mark as trained
        self.is_trained = True

        return val_accuracy if self.model_type == 'nn' else accuracy

    def predict_sign(self, landmarks):
        """
        Predict the ASL sign from hand landmarks using advanced features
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

        if self.model_type == 'nn':
            # Neural network prediction
            prediction_probs = self.model.predict(features_scaled, verbose=0)
            prediction = np.argmax(prediction_probs[0])
            confidence = np.max(prediction_probs[0])
        else:
            # Traditional ML prediction
            prediction = self.model.predict(features_scaled)[0]
            confidence = max(self.model.predict_proba(features_scaled)[0])

        sign_label = self.reverse_label_map[prediction]
        sign_meaning = self.meaning_map[prediction]

        return sign_label, sign_meaning, confidence

    def save_model(self, filepath):
        """
        Save the trained advanced model with sign meanings
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_map': self.label_map,
            'reverse_label_map': self.reverse_label_map,
            'meaning_map': self.meaning_map,
            'is_trained': self.is_trained,
            'model_type': self.model_type
        }

        # Handle saving differently for neural network vs traditional models
        if self.model_type == 'nn':
            # Save neural network separately
            model_weights_path = filepath.replace('.pkl', '_weights.h5')
            self.model.save_weights(model_weights_path)
            
            # Save other data as pickle
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'scaler': self.scaler,
                    'label_map': self.label_map,
                    'reverse_label_map': self.reverse_label_map,
                    'meaning_map': self.meaning_map,
                    'is_trained': self.is_trained,
                    'model_type': self.model_type,
                    'model_weights_path': model_weights_path
                }, f)
        else:
            # Save traditional model as pickle
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)

        print(f"Advanced ASL sign model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a trained advanced ASL sign model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        # Handle loading differently for neural network vs traditional models
        if model_data.get('model_type') == 'nn':
            # For neural network, we need to reconstruct the architecture
            self.scaler = model_data['scaler']
            self.label_map = model_data['label_map']
            self.reverse_label_map = model_data['reverse_label_map']
            self.meaning_map = model_data['meaning_map']
            self.is_trained = model_data['is_trained']
            self.model_type = model_data['model_type']
            
            # Determine the number of classes to reconstruct the model
            n_classes = len(self.reverse_label_map)
            input_shape = 2000  # This should match the feature size
            
            # Rebuild model architecture
            self.model = keras.Sequential([
                layers.Dense(512, activation='relu', input_shape=(input_shape,)),
                layers.Dropout(0.3),
                layers.Dense(256, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(128, activation='relu'),
                layers.Dropout(0.2),
                layers.Dense(64, activation='relu'),
                layers.Dense(n_classes, activation='softmax')
            ])
            
            self.model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Load weights from separate file
            weights_path = model_data['model_weights_path']
            self.model.load_weights(weights_path)
        else:
            # Traditional model
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_map = model_data['label_map']
            self.reverse_label_map = model_data['reverse_label_map']
            self.meaning_map = model_data['meaning_map']
            self.is_trained = model_data['is_trained']
            self.model_type = model_data['model_type']

        print(f"Advanced ASL sign model loaded from {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Advanced ASL Sign Training System')
    parser.add_argument('--mode', '-m', choices=['camera', 'load'],
                        default='camera', help='Operation mode: camera, load')
    parser.add_argument('--sign-name', '-s', required=True,
                        help='Name of the sign to collect (for camera mode)')
    parser.add_argument('--num-samples', '-n', type=int, default=100,
                        help='Number of samples to collect (for camera mode)')
    parser.add_argument('--model-path', default='models/advanced_asl_model.pkl',
                        help='Path to model file (for load mode)')
    parser.add_argument('--model-type', '-t', choices=['nn', 'rf', 'svm', 'mlp'], default='nn',
                        help='Type of model to use: Neural Network (nn), Random Forest (rf), Support Vector Machine (svm), or Multi-layer Perceptron (mlp)')

    args = parser.parse_args()

    trainer = AdvancedASLTrainer(model_type=args.model_type)

    if args.mode == 'camera':
        # Collect data from camera
        print(f"\nCollecting data for sign: {args.sign_name}")
        if args.sign_name in trainer.predefined_meanings:
            print(f"Sign meaning: {trainer.predefined_meanings[args.sign_name]}")

        X, y = trainer.collect_training_data_from_camera(args.sign_name, args.num_samples)

        if len(X) > 0:
            # Train the model
            accuracy = trainer.train_model(X, y)

            # Save the trained model
            os.makedirs("models", exist_ok=True)
            trainer.save_model(args.model_path)
            print("Advanced training complete!")
        else:
            print("No data collected - exiting.")
            return

    elif args.mode == 'load':
        # Load and test the model
        print("\nLoading model for testing...")
        try:
            trainer.load_model(args.model_path)
            print("Model loaded successfully.")
        except FileNotFoundError:
            print(f"Model file {args.model_path} not found.")
            return


if __name__ == "__main__":
    main()