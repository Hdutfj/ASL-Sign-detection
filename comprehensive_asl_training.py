"""
Comprehensive ASL Training System with Advanced Features and Model Training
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
import mediapipe as mp
from collections import Counter
import json
import time


class ComprehensiveASLTrainer:
    """
    Comprehensive trainer with advanced features, multiple model types and better training techniques
    """
    def __init__(self, model_type='rf'):
        self.processor = HandLandmarkProcessor()
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.model = None
        self.is_trained = False
        
        # Initialize model based on type
        if model_type == 'rf':
            self.model = RandomForestClassifier(n_estimators=300, random_state=42, max_depth=20, min_samples_split=3, min_samples_leaf=2)
        elif model_type == 'svm':
            self.model = SVC(kernel='rbf', probability=True, C=1.5, gamma='scale')
        elif model_type == 'mlp':
            self.model = MLPClassifier(hidden_layer_sizes=(512, 256, 128), max_iter=1000, random_state=42, alpha=0.01)
        else:
            # Default to RandomForest
            self.model = RandomForestClassifier(n_estimators=300, random_state=42, max_depth=20, min_samples_split=3, min_samples_leaf=2)
        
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
            # Gestures and expressions
            'thumb_up': 'Good job! / Excellent! / Approval!',
            'peace': 'Peace sign! / Victory! / Calm!',
            'okay': 'Okay! / That\'s fine! / Everything is good!',
            'rock': 'Rock on! / Metal! / Awesome!',
            'fist': 'Fist bump! / Strength! / Unity!',
            'wave': 'Hello! / Goodbye! / Wave to someone!',
            'clap': 'Clapping! / Applause! / Well done!',
            'point_up': 'Pointing up! / Look up! / Up there!',
            'point_down': 'Pointing down! / Look down! / Down there!',
            'point_left': 'Pointing left! / Look left! / That way!',
            'point_right': 'Pointing right! / Look right! / That way!',
            'stop': 'Stop! / Hold it! / Wait!',
            'victory': 'Victory sign! / Peace! / Win!',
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
            # Family
            'family': 'Family.',
            'mother': 'Mother.',
            'father': 'Father.',
            'mom': 'Mom.',
            'dad': 'Dad.',
            'parent': 'Parent.',
            'parents': 'Parents.',
            'brother': 'Brother.',
            'sister': 'Sister.',
            'brothers': 'Brothers.',
            'sisters': 'Sisters.',
            'child': 'Child.',
            'children': 'Children.',
            'son': 'Son.',
            'daughter': 'Daughter.',
            'baby': 'Baby.',
            'man': 'Man.',
            'woman': 'Woman.',
            'person': 'Person.',
            'people': 'People.',
            # Food and drinks
            'food': 'Food.',
            'eat': 'Eat.',
            'drink': 'Drink.',
            'water': 'Water.',
            'milk': 'Milk.',
            'coffee': 'Coffee.',
            'tea': 'Tea.',
            'juice': 'Juice.',
            'bread': 'Bread.',
            'rice': 'Rice.',
            'meat': 'Meat.',
            'vegetable': 'Vegetable.',
            'fruit': 'Fruit.',
            'apple': 'Apple.',
            'banana': 'Banana.',
            'orange': 'Orange.',
            'grape': 'Grape.',
            'strawberry': 'Strawberry.',
            # Time
            'time': 'Time.',
            'clock': 'Clock.',
            'watch': 'Watch.',
            'morning': 'Morning.',
            'afternoon': 'Afternoon.',
            'evening': 'Evening.',
            'night': 'Night.',
            'day': 'Day.',
            'today': 'Today.',
            'tomorrow': 'Tomorrow.',
            'yesterday': 'Yesterday.',
            'week': 'Week.',
            'month': 'Month.',
            'year': 'Year.',
            'now': 'Now.',
            'later': 'Later.',
            'early': 'Early.',
            'late': 'Late.',
            # Colors
            'color': 'Color.',
            'red': 'Red.',
            'blue': 'Blue.',
            'green': 'Green.',
            'yellow': 'Yellow.',
            'orange': 'Orange.',
            'purple': 'Purple.',
            'pink': 'Pink.',
            'brown': 'Brown.',
            'black': 'Black.',
            'white': 'White.',
            'gray': 'Gray.',
            'silver': 'Silver.',
            'gold': 'Gold.',
            # Numbers
            'one': 'One.',
            'two': 'Two.',
            'three': 'Three.',
            'four': 'Four.',
            'five': 'Five.',
            'six': 'Six.',
            'seven': 'Seven.',
            'eight': 'Eight.',
            'nine': 'Nine.',
            'ten': 'Ten.',
            'hundred': 'Hundred.',
            'thousand': 'Thousand.',
            # Animals
            'animal': 'Animal.',
            'dog': 'Dog.',
            'cat': 'Cat.',
            'bird': 'Bird.',
            'fish': 'Fish.',
            'horse': 'Horse.',
            'cow': 'Cow.',
            'pig': 'Pig.',
            'sheep': 'Sheep.',
            'chicken': 'Chicken.',
            'duck': 'Duck.',
            'rabbit': 'Rabbit.',
            'mouse': 'Mouse.',
            'elephant': 'Elephant.',
            'lion': 'Lion.',
            'tiger': 'Tiger.',
            'bear': 'Bear.',
            'monkey': 'Monkey.',
            'snake': 'Snake.',
            'turtle': 'Turtle.',
            # Transportation
            'car': 'Car.',
            'bus': 'Bus.',
            'train': 'Train.',
            'bicycle': 'Bicycle.',
            'motorcycle': 'Motorcycle.',
            'airplane': 'Airplane.',
            'boat': 'Boat.',
            'ship': 'Ship.',
            'truck': 'Truck.',
            'taxi': 'Taxi.',
            'walk': 'Walk.',
            'run': 'Run.',
            'drive': 'Drive.',
            'fly': 'Fly.',
            'ride': 'Ride.',
            # Places
            'house': 'House.',
            'home': 'Home.',
            'apartment': 'Apartment.',
            'room': 'Room.',
            'kitchen': 'Kitchen.',
            'bedroom': 'Bedroom.',
            'bathroom': 'Bathroom.',
            'school': 'School.',
            'work': 'Work.',
            'office': 'Office.',
            'hospital': 'Hospital.',
            'store': 'Store.',
            'restaurant': 'Restaurant.',
            'park': 'Park.',
            'city': 'City.',
            'town': 'Town.',
            'country': 'Country.',
            'world': 'World.',
            # Actions/verbs
            'go': 'Go.',
            'come': 'Come.',
            'sit': 'Sit.',
            'stand': 'Stand.',
            'walk': 'Walk.',
            'run': 'Run.',
            'sleep': 'Sleep.',
            'wake_up': 'Wake up.',
            'work': 'Work.',
            'play': 'Play.',
            'study': 'Study.',
            'read': 'Read.',
            'write': 'Write.',
            'speak': 'Speak.',
            'listen': 'Listen.',
            'think': 'Think.',
            'learn': 'Learn.',
            'teach': 'Teach.',
            'buy': 'Buy.',
            'sell': 'Sell.',
            'give': 'Give.',
            'take': 'Take.',
            'help': 'Help.',
            'hurt': 'Hurt.',
            'break': 'Break.',
            'fix': 'Fix.',
            'open': 'Open.',
            'close': 'Close.',
            'hot': 'Hot.',
            'cold': 'Cold.',
            'big': 'Big.',
            'small': 'Small.',
            'good': 'Good.',
            'bad': 'Bad.',
            'fast': 'Fast.',
            'slow': 'Slow.',
            'new': 'New.',
            'old': 'Old.',
        }

    def extract_advanced_features(self, hand_landmarks):
        """
        Extract advanced features from hand landmarks for better ASL sign recognition
        """
        if not hand_landmarks or len(hand_landmarks) < 21:
            return []

        features = []
        
        # Convert landmarks to numpy array
        landmarks = np.array(hand_landmarks)
        
        # 1. Distance-based features - all inter-landmark distances
        for i in range(len(landmarks)):
            for j in range(i+1, len(landmarks)):
                dist = np.linalg.norm(landmarks[i] - landmarks[j])
                features.append(dist)
        
        # 2. Angle-based features - all possible angles between landmarks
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
        
        # 6. Hand shape features using cross products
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

    def collect_training_data_from_camera(self, sign_label, num_samples=100):
        """
        Collect training data directly from camera for a specific ASL sign
        """
        print(f"Collecting {num_samples} samples for ASL sign: {sign_label}")
        if sign_label in self.predefined_meanings:
            print(f"This sign means: {self.predefined_meanings[sign_label]}")
        print("Position your hand in the sign and press SPACE to capture, 'q' to quit")
        print("Ensure good lighting and clear view of your hand")

        cap = cv2.VideoCapture(0)
        features = []
        labels = []
        sample_count = 0

        # Initialize MediaPipe Hands for this session
        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.75,  # Increased confidence for better quality
            min_tracking_confidence=0.7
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
            cv2.putText(frame, "Make sure hand is clearly visible", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)

            # Process frame with MediaPipe
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)

            # Draw landmarks if found
            hand_detected = False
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
                    features_vector = self.extract_advanced_features(hand_landmarks_list)
                    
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
                        hand_detected = True
                        print(f"Captured sample {sample_count}/{num_samples}")
                    else:
                        print("Could not extract features from landmarks, try repositioning your hand.")
            else:
                cv2.putText(frame, "NO HAND DETECTED", (frame.shape[1]//2 - 100, frame.shape[0]//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow('Collecting ASL Sign Data', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        # Release resources
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

        return np.array(features, dtype=np.float32), np.array(labels)

    def train_model(self, X, y):
        """
        Train the comprehensive ASL sign recognition model with advanced techniques
        """
        if len(X) == 0:
            raise ValueError("No training data available")

        print(f"Training comprehensive model with {len(X)} samples...")

        # Convert to numpy arrays
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)

        # Split data into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        # If we have multiple classes, also try stratifying differently
        if len(np.unique(y)) > 1:
            # Train the model
            self.model.fit(X_train_scaled, y_train)

            # Validate the model
            if hasattr(self.model, 'predict_proba'):
                y_pred_proba = self.model.predict_proba(X_val_scaled)
                y_pred = self.model.predict(X_val_scaled)
                # Calculate confidence-based accuracy
                confidences = np.max(y_pred_proba, axis=1)
                accuracy = accuracy_score(y_val, y_pred)
            else:
                y_pred = self.model.predict(X_val_scaled)
                accuracy = accuracy_score(y_val, y_pred)
                confidences = np.ones(len(y_val))  # Placeholder for non-probability models

            print(f"Comprehensive model trained with validation accuracy: {accuracy:.2f}")

            # Generate detailed classification report
            target_names = [self.reverse_label_map[i] for i in sorted(self.reverse_label_map.keys())]
            print("\nDetailed Classification Report:")
            print(classification_report(y_val, y_pred, target_names=target_names))
        else:
            # Single class training
            self.model.fit(X_train_scaled, y_train)
            y_pred = self.model.predict(X_val_scaled)
            accuracy = accuracy_score(y_val, y_pred)
            print(f"Model trained for single class with accuracy: {accuracy:.2f}")

        # Mark as trained
        self.is_trained = True

        return accuracy

    def predict_sign(self, landmarks):
        """
        Predict the ASL sign from hand landmarks using advanced features
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        if len(landmarks) == 0:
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
            confidence = 0.8  # Default high confidence for models without probability

        sign_label = self.reverse_label_map[prediction]
        sign_meaning = self.meaning_map[prediction]

        return sign_label, sign_meaning, confidence

    def save_model(self, filepath):
        """
        Save the trained comprehensive model with sign meanings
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

        print(f"Comprehensive ASL sign model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a trained comprehensive ASL sign model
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

        print(f"Comprehensive ASL sign model loaded from {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Comprehensive ASL Sign Training System')
    parser.add_argument('--mode', '-m', choices=['camera', 'load', 'list'],
                        default='camera', help='Operation mode: camera, load, list')
    parser.add_argument('--sign-name', '-s',
                        help='Name of the sign to collect (for camera mode)')
    parser.add_argument('--num-samples', '-n', type=int, default=100,
                        help='Number of samples to collect (for camera mode)')
    parser.add_argument('--model-path', default='models/comprehensive_asl_model.pkl',
                        help='Path to model file (for load mode)')
    parser.add_argument('--model-type', '-t', choices=['rf', 'svm', 'mlp'], default='rf',
                        help='Type of model to use: Random Forest (rf), Support Vector Machine (svm), or Multi-layer Perceptron (mlp)')

    args = parser.parse_args()

    if args.mode == 'list':
        trainer = ComprehensiveASLTrainer()
        print("\nAvailable ASL Signs and Meanings:")
        print("="*50)
        
        # Group signs by category
        categories = {
            'Alphabet': [k for k in trainer.predefined_meanings.keys() if len(k) == 1 and k.isalpha()],
            'Gestures': [k for k in trainer.predefined_meanings.keys() if k in ['thumb_up', 'peace', 'okay', 'rock', 'fist', 'wave', 'clap']],
            'Greetings': [k for k in trainer.predefined_meanings.keys() if 'hello' in k or 'good' in k or k in ['bye', 'hi']],
            'Common Expressions': [k for k in trainer.predefined_meanings.keys() if k in ['yes', 'no', 'please', 'thank_you', 'sorry', 'help', 'stop', 'wait']],
            'Emotions': [k for k in trainer.predefined_meanings.keys() if k in ['happy', 'sad', 'angry', 'excited', 'tired', 'love', 'hate']],
            'Personal Pronouns': [k for k in trainer.predefined_meanings.keys() if k in ['i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'my', 'your']],
            'Family': [k for k in trainer.predefined_meanings.keys() if any(fam in k for fam in ['mother', 'father', 'mom', 'dad', 'family', 'brother', 'sister', 'child'])],
            'Food & Drinks': [k for k in trainer.predefined_meanings.keys() if any(food in k for food in ['food', 'eat', 'drink', 'water', 'milk', 'coffee', 'tea', 'bread', 'fruit', 'apple'])],
            'Time': [k for k in trainer.predefined_meanings.keys() if any(time in k for time in ['time', 'morning', 'evening', 'night', 'today', 'tomorrow', 'yesterday'])],
            'Colors': [k for k in trainer.predefined_meanings.keys() if k in ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown', 'black', 'white', 'gray']],
            'Numbers': [k for k in trainer.predefined_meanings.keys() if any(num in k for num in ['one', 'two', 'three', 'four', 'five', 'ten', 'hundred', 'thousand'])],
            'Animals': [k for k in trainer.predefined_meanings.keys() if any(animal in k for animal in ['dog', 'cat', 'bird', 'fish', 'horse', 'cow', 'pig'])],
            'Transportation': [k for k in trainer.predefined_meanings.keys() if any(trans in k for trans in ['car', 'bus', 'train', 'bicycle', 'airplane', 'boat'])],
            'Places': [k for k in trainer.predefined_meanings.keys() if any(place in k for place in ['house', 'home', 'school', 'work', 'hospital', 'store', 'restaurant', 'park'])],
            'Actions': [k for k in trainer.predefined_meanings.keys() if any(action in k for action in ['go', 'come', 'sit', 'stand', 'walk', 'run', 'sleep', 'work', 'play', 'read', 'write'])]
        }

        for category, signs in categories.items():
            if signs:
                print(f"\n{category}:")
                for sign in sorted(signs):
                    meaning = trainer.predefined_meanings[sign]
                    print(f"  - {sign}: {meaning}")

        print(f"\nTotal signs in database: {len(trainer.predefined_meanings)}")
        return

    trainer = ComprehensiveASLTrainer(model_type=args.model_type)

    if args.mode == 'camera':
        # Collect data from camera
        print("\nAvailable signs to train:")
        alphabet_signs = [k for k in trainer.predefined_meanings.keys() if len(k) == 1 and k.isalpha()]
        common_signs = ['hello', 'thank_you', 'please', 'yes', 'no', 'sorry', 'i_love_you', 'you_are_welcome', 'thumb_up', 'peace', 'okay', 'rock']

        print("Single letters:", ', '.join(alphabet_signs[:10]), "...")
        print("Common signs:", ', '.join(common_signs))

        # Use command line argument or prompt for sign name
        if args.sign_name:
            sign_name = args.sign_name
        else:
            sign_name = input("\nEnter the name of the sign to collect (or type 'custom' for your own sign): ").strip().lower()

        if sign_name == 'custom':
            sign_name = input("Enter your custom sign name: ").strip().lower()
            sign_meaning = input(f"Enter the meaning for '{sign_name}': ").strip()
            trainer.predefined_meanings[sign_name] = sign_meaning
        elif sign_name not in trainer.predefined_meanings:
            print(f"Sign '{sign_name}' not found in predefined meanings.")
            print(f"You can add it as a custom sign or choose from available signs.")
            return

        num_samples = args.num_samples

        print(f"Collecting data for sign: {sign_name}")
        if sign_name in trainer.predefined_meanings:
            print(f"Sign meaning: {trainer.predefined_meanings[sign_name]}")

        X, y = trainer.collect_training_data_from_camera(sign_name, num_samples)

        if len(X) > 0:
            # Train the model
            accuracy = trainer.train_model(X, y)

            # Save the trained model
            os.makedirs("models", exist_ok=True)
            trainer.save_model(args.model_path)
            print("Comprehensive training complete!")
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