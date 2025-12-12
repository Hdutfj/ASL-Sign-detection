import cv2
import mediapipe as mp
import numpy as np
import json
from typing import List, Tuple, Dict


class HandLandmarkProcessor:
    """
    Processes hand landmarks using MediaPipe for ASL recognition
    """
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Initialize drawing utilities
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize face mesh for upper body features
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

    def get_hand_landmarks(self, image: np.ndarray) -> List:
        """
        Extract hand landmarks from image
        """
        # Convert BGR image to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image and find hands
        results = self.hands.process(image_rgb)
        
        # Return landmarks if hands are detected
        landmarks_list = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                hand_data = []
                for landmark in hand_landmarks.landmark:
                    hand_data.append([landmark.x, landmark.y, landmark.z])
                landmarks_list.append(hand_data)
                
        return landmarks_list

    def get_face_landmarks(self, image: np.ndarray) -> List:
        """
        Extract face landmarks from image (for upper body posture)
        """
        # Convert BGR image to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image and find faces
        results = self.face_mesh.process(image_rgb)
        
        # Return landmarks if faces are detected
        landmarks_list = []
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                face_data = []
                for landmark in face_landmarks.landmark:
                    face_data.append([landmark.x, landmark.y, landmark.z])
                landmarks_list.append(face_data)
                
        return landmarks_list

    def draw_landmarks_on_image(self, image: np.ndarray, results) -> np.ndarray:
        """
        Draw hand landmarks on the image for visualization
        """
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        return image

    def normalize_landmarks(self, landmarks: List[List[float]], reference_idx: int = 0) -> List[List[float]]:
        """
        Normalize landmarks based on a reference point (typically wrist)
        """
        if not landmarks:
            return []
            
        # Select reference point (usually the wrist - landmark 0)
        ref_point = landmarks[reference_idx]
        
        # Calculate distances from reference point and normalize
        normalized = []
        for lm in landmarks:
            new_lm = [lm[i] - ref_point[i] for i in range(3)]
            normalized.append(new_lm)
        
        return normalized

    def extract_features(self, hand_landmarks: List[List[float]]) -> List[float]:
        """
        Extract meaningful features from hand landmarks
        """
        if not hand_landmarks:
            return []

        features = []

        # Calculate distances between fingertips and palm
        # Thumb tip (4) to palm (0)
        thumb_dist = np.sqrt(sum((np.array(hand_landmarks[4]) - np.array(hand_landmarks[0])) ** 2))
        features.append(thumb_dist)

        # Index finger tip (8) to palm (0)
        index_dist = np.sqrt(sum((np.array(hand_landmarks[8]) - np.array(hand_landmarks[0])) ** 2))
        features.append(index_dist)

        # Middle finger tip (12) to palm (0)
        middle_dist = np.sqrt(sum((np.array(hand_landmarks[12]) - np.array(hand_landmarks[0])) ** 2))
        features.append(middle_dist)

        # Ring finger tip (16) to palm (0)
        ring_dist = np.sqrt(sum((np.array(hand_landmarks[16]) - np.array(hand_landmarks[0])) ** 2))
        features.append(ring_dist)

        # Pinky tip (20) to palm (0)
        pinky_dist = np.sqrt(sum((np.array(hand_landmarks[20]) - np.array(hand_landmarks[0])) ** 2))
        features.append(pinky_dist)

        # Calculate angles between fingers
        for i in [8, 12, 16, 20]:  # Tips of fingers
            for j in [6, 10, 14, 18]:  # Mid joints
                angle = np.arccos(np.clip(
                    np.dot(hand_landmarks[i][:2], hand_landmarks[j][:2]) /
                    (np.linalg.norm(hand_landmarks[i][:2]) * np.linalg.norm(hand_landmarks[j][:2])),
                    -1.0, 1.0
                ))
                features.append(angle)

        # Add all landmark coordinates as features
        for landmark in hand_landmarks:
            features.extend(landmark[:2])  # x, y (skip z for now)

        return features

    def extract_enhanced_features(self, hand_landmarks: List[List[float]]) -> List[float]:
        """
        Extract enhanced features from hand landmarks for better ASL sign recognition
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