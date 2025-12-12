"""
Model evaluation script for ASL gesture recognition.
This script loads the trained model and evaluates its performance on a test set.
"""

import os
import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from train_model import ASLGesturesTrainer
from utils import HandLandmarkProcessor


def evaluate_model(model_path="models/asl_gesture_model.pkl", test_data_dir="data/asl"):
    """
    Evaluate the trained model on test data
    """
    print("Loading model and test data...")
    
    # Initialize trainer and load model
    trainer = ASLGesturesTrainer()
    
    try:
        trainer.load_model(model_path)
    except FileNotFoundError:
        print(f"Model not found at {model_path}. Please train the model first.")
        return
    
    # Load test data
    processor = HandLandmarkProcessor()
    test_features = []
    test_labels = []
    
    # Get all gesture classes
    gesture_classes = [d for d in os.listdir(test_data_dir) 
                      if os.path.isdir(os.path.join(test_data_dir, d))]
    
    print(f"Evaluating on {len(gesture_classes)} gesture classes: {gesture_classes}")
    
    # Create reverse label mapping for evaluation
    eval_label_map = {gesture: idx for idx, gesture in enumerate(gesture_classes)}
    reverse_eval_map = {idx: gesture for gesture, idx in eval_label_map.items()}
    
    # Process each gesture class
    for gesture_class in gesture_classes:
        gesture_path = os.path.join(test_data_dir, gesture_class)
        image_files = [f for f in os.listdir(gesture_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"Processing {len(image_files)} test images for gesture: {gesture_class}")
        
        for img_file in image_files[:50]:  # Limit to 50 images per class to avoid overloading
            img_path = os.path.join(gesture_path, img_file)
            image = cv2.imread(img_path)
            
            if image is not None:
                # Extract hand landmarks
                hand_landmarks_list = processor.get_hand_landmarks(image)
                
                # Process each hand detected in the image
                for hand_landmarks in hand_landmarks_list:
                    # Normalize landmarks
                    normalized_landmarks = processor.normalize_landmarks(hand_landmarks)
                    
                    # Extract features
                    features_vector = processor.extract_features(normalized_landmarks)
                    
                    if len(features_vector) > 0:
                        test_features.append(features_vector)
                        test_labels.append(eval_label_map[gesture_class])
    
    if len(test_features) == 0:
        print("No test data found!")
        return
    
    print(f"Testing on {len(test_features)} samples...")
    
    # Make predictions
    predicted_labels = []
    prediction_confidences = []
    
    for features in test_features:
        try:
            # Direct prediction using the model
            prediction = trainer.model.predict([features])[0]
            confidence = max(trainer.model.predict_proba([features])[0])
            
            predicted_labels.append(prediction)
            prediction_confidences.append(confidence)
        except:
            # If prediction fails, add a default value
            predicted_labels.append(-1)
            prediction_confidences.append(0.0)
    
    # Convert to numpy arrays
    true_labels = np.array(test_labels)
    pred_labels = np.array(predicted_labels)
    
    # Calculate accuracy
    valid_predictions = pred_labels != -1
    accuracy = np.mean(true_labels[valid_predictions] == pred_labels[valid_predictions])
    
    print(f"\nOverall Accuracy: {accuracy:.2f}")
    
    # Generate classification report for valid predictions
    if np.any(valid_predictions):
        print("\nClassification Report:")
        print(classification_report(
            true_labels[valid_predictions],
            pred_labels[valid_predictions],
            target_names=[reverse_eval_map[i] for i in sorted(reverse_eval_map.keys())]
        ))
        
        # Plot confusion matrix
        cm = confusion_matrix(true_labels[valid_predictions], pred_labels[valid_predictions])
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=[reverse_eval_map[i] for i in sorted(reverse_eval_map.keys())],
                   yticklabels=[reverse_eval_map[i] for i in sorted(reverse_eval_map.keys())])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        print("Confusion matrix saved as confusion_matrix.png")
        plt.show()
    
    # Plot confidence distribution
    plt.figure(figsize=(10, 6))
    plt.hist(prediction_confidences, bins=20, edgecolor='black')
    plt.title('Distribution of Prediction Confidences')
    plt.xlabel('Confidence')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig('confidence_distribution.png')
    print("Confidence distribution saved as confidence_distribution.png")
    plt.show()


def main():
    print("ASL Gesture Recognition Model Evaluator")
    evaluate_model()


if __name__ == "__main__":
    main()