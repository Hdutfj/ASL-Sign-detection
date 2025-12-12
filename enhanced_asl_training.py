"""
Enhanced ASL Training with Better Features and Model Architecture
"""
import cv2
import numpy as np
import os
import pickle
import sys
import argparse
from utils import HandLandmarkProcessor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
from collections import Counter
import mediapipe as mp
from scipy.spatial.distance import pdist, squareform
from scipy.spatial import distance


class EnhancedASLSignTrainer:
    """
    Enhanced trainer with better feature extraction and model architecture
    """
    def __init__(self, model_type='rf'):
        self.processor = HandLandmarkProcessor()
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.is_trained = False
        
        # Initialize model based on type
        if model_type == 'rf':
            self.model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=15, min_samples_split=5)
        elif model_type == 'svm':
            self.model = SVC(kernel='rbf', probability=True, C=1.0, gamma='scale')
        elif model_type == 'mlp':
            self.model = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500, random_state=42)
        else:
            self.model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=15, min_samples_split=5)
        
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
        }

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
        # Convexity defects could be calculated but are complex
        # Instead, we'll calculate area of triangles formed by key landmarks
        key_points = [0, 4, 8, 12, 16, 20]  # Wrist and finger tips
        for i in range(len(key_points)):
            for j in range(i+1, len(key_points)):
                for k in range(j+1, len(key_points)):
                    if key_points[i] < len(landmarks) and key_points[j] < len(landmarks) and key_points[k] < len(landmarks):
                        a, b, c = landmarks[key_points[i]], landmarks[key_points[j]], landmarks[key_points[k]]
                        area = 0.5 * np.linalg.norm(np.cross(b-a, c-a))
                        features.append(area)
        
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
                    normalized_landmarks = self.processor.normalize_landmarks(hand_landmarks_list)
                    features_vector = self.extract_enhanced_features(normalized_landmarks)
                    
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
                continue  # The capture happens in the above if block
            elif key == ord('q'):
                break

        # Release resources
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

        return np.array(features, dtype=object), np.array(labels)

    def train_model(self, X, y):
        """
        Train the enhanced ASL sign recognition model
        """
        if len(X) == 0:
            raise ValueError("No training data available")

        print(f"Training enhanced model with {len(X)} samples...")

        # Convert X to proper format for sklearn
        X = np.array([x for x in X])  # Ensure we have a proper array
        y = np.array(y)

        # Split data into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        # Train the model
        self.model.fit(X_train_scaled, y_train)

        # Validate the model
        y_pred = self.model.predict(X_val_scaled)
        accuracy = accuracy_score(y_val, y_pred)

        print(f"Enhanced model trained with validation accuracy: {accuracy:.2f}")

        # Generate detailed classification report
        if len(np.unique(y)) > 1:  # Only show classification report if we have multiple classes
            target_names = [self.reverse_label_map[i] for i in sorted(self.reverse_label_map.keys())]
            print("\nDetailed Classification Report:")
            print(classification_report(y_val, y_pred, target_names=target_names))

        # Mark as trained
        self.is_trained = True

        return accuracy

    def predict_sign(self, landmarks):
        """
        Predict the ASL sign from hand landmarks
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
        sign_meaning = self.meaning_map[prediction]

        return sign_label, sign_meaning, confidence

    def save_model(self, filepath):
        """
        Save the trained enhanced model with sign meanings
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

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Enhanced ASL sign model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a trained enhanced ASL sign model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_map = model_data['label_map']
        self.reverse_label_map = model_data['reverse_label_map']
        self.meaning_map = model_data['meaning_map']
        self.is_trained = model_data['is_trained']
        self.model_type = model_data.get('model_type', 'rf')

        print(f"Enhanced ASL sign model loaded from {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Enhanced ASL Sign Training System')
    parser.add_argument('--mode', '-m', choices=['camera', 'load'],
                        default='camera', help='Operation mode: camera, load')
    parser.add_argument('--sign-name', '-s', required=True,
                        help='Name of the sign to collect (for camera mode)')
    parser.add_argument('--num-samples', '-n', type=int, default=100,
                        help='Number of samples to collect (for camera mode)')
    parser.add_argument('--model-path', default='models/enhanced_asl_model.pkl',
                        help='Path to model file (for load mode)')
    parser.add_argument('--model-type', '-t', choices=['rf', 'svm', 'mlp'], default='rf',
                        help='Type of model to use: Random Forest (rf), Support Vector Machine (svm), or Multi-layer Perceptron (mlp)')

    args = parser.parse_args()

    trainer = EnhancedASLSignTrainer(model_type=args.model_type)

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
            print("Enhanced training complete!")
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