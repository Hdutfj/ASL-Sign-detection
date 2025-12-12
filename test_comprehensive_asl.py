"""
Test script to verify the comprehensive ASL training and detection system
"""
import os
import cv2
import numpy as np
from comprehensive_asl_training import ComprehensiveASLTrainer
from utils import HandLandmarkProcessor


def test_feature_extraction():
    """
    Test the advanced feature extraction
    """
    print("Testing advanced feature extraction...")
    
    # Create a dummy landmark (simulated hand landmarks)
    dummy_landmarks = []
    for i in range(21):  # 21 hand landmarks
        dummy_landmarks.append([i*0.05, i*0.05, i*0.01])  # x, y, z coordinates
    
    trainer = ComprehensiveASLTrainer()
    features = trainer.extract_advanced_features(dummy_landmarks)
    
    print(f"Extracted {len(features)} features from landmarks")
    print(f"Feature vector shape: {np.array(features).shape}")
    
    return len(features) > 0


def test_model_training():
    """
    Test the model training process with simulated data
    """
    print("\nTesting model training...")
    
    # Create simulated training data
    trainer = ComprehensiveASLTrainer(model_type='rf')
    
    # Create dummy features and labels
    dummy_features = []
    dummy_labels = []
    
    # Create 10 samples for 2 different signs
    for i in range(10):
        # Simulate features for 'A' sign
        dummy_features.append([j * 0.1 for j in range(2000)])  # 2000 features to match our system
        dummy_labels.append(0)
        
        # Simulate features for 'B' sign  
        dummy_features.append([j * 0.2 for j in range(2000)])
        dummy_labels.append(1)
    
    dummy_features = np.array(dummy_features, dtype=np.float32)
    dummy_labels = np.array(dummy_labels, dtype=np.int32)
    
    # Add sign mappings
    trainer.label_map = {'A': 0, 'B': 1}
    trainer.reverse_label_map = {0: 'A', 1: 'B'}
    trainer.meaning_map = {0: 'A', 1: 'B'}
    
    try:
        accuracy = trainer.train_model(dummy_features, dummy_labels)
        print(f"Training completed with accuracy: {accuracy:.2f}")
        return True
    except Exception as e:
        print(f"Training failed: {e}")
        return False


def test_model_prediction():
    """
    Test the model prediction
    """
    print("\nTesting model prediction...")
    
    # Create simulated data for prediction
    dummy_landmarks = []
    for i in range(21):  # 21 hand landmarks
        dummy_landmarks.append([i*0.05, i*0.05, i*0.01])  # x, y, z coordinates
    
    trainer = ComprehensiveASLTrainer(model_type='rf')
    
    # Create a simple model for testing
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    
    X = np.random.rand(20, 2000)  # 20 samples, 2000 features
    y = np.random.randint(0, 2, 20)  # 2 classes
    
    trainer.scaler = StandardScaler()
    X_scaled = trainer.scaler.fit_transform(X)
    
    trainer.model = RandomForestClassifier(n_estimators=10)
    trainer.model.fit(X_scaled, y)
    
    # Add mappings
    trainer.reverse_label_map = {0: 'A', 1: 'B'}
    trainer.meaning_map = {0: 'Letter A', 1: 'Letter B'}
    trainer.is_trained = True
    
    try:
        label, meaning, confidence = trainer.predict_sign(dummy_landmarks)
        print(f"Prediction: {label}, Meaning: {meaning}, Confidence: {confidence:.2f}")
        return True
    except Exception as e:
        print(f"Prediction failed: {e}")
        return False


def list_available_signs():
    """
    List all available signs in the comprehensive trainer
    """
    print("\nAvailable ASL Signs and Meanings:")
    print("="*50)
    
    trainer = ComprehensiveASLTrainer()
    
    # Group signs by category
    categories = {
        'Alphabet': [k for k in trainer.predefined_meanings.keys() if len(k) == 1 and k.isalpha()],
        'Gestures': [k for k in trainer.predefined_meanings.keys() if k in ['thumb_up', 'peace', 'okay', 'rock', 'fist', 'wave', 'clap']],
        'Greetings': [k for k in trainer.predefined_meanings.keys() if 'hello' in k or 'good' in k or k in ['bye', 'hi']],
        'Common Expressions': [k for k in trainer.predefined_meanings.keys() if k in ['yes', 'no', 'please', 'thank_you', 'sorry', 'help', 'stop', 'wait']],
        'Emotions': [k for k in trainer.predefined_meanings.keys() if k in ['happy', 'sad', 'angry', 'excited', 'tired', 'love', 'hate']],
    }

    for category, signs in categories.items():
        if signs:
            print(f"\n{category}:")
            for sign in sorted(signs):
                meaning = trainer.predefined_meanings[sign]
                print(f"  - {sign}: {meaning}")

    print(f"\nTotal signs in database: {len(trainer.predefined_meanings)}")


if __name__ == "__main__":
    print("Testing Comprehensive ASL Training System...")
    
    # Test each component
    feature_test = test_feature_extraction()
    training_test = test_model_training()
    prediction_test = test_model_prediction()
    
    print(f"\nFeature Extraction: {'PASS' if feature_test else 'FAIL'}")
    print(f"Model Training: {'PASS' if training_test else 'FAIL'}")
    print(f"Model Prediction: {'PASS' if prediction_test else 'FAIL'}")
    
    # Show available signs
    list_available_signs()
    
    print("\nTesting completed!")