# Enhanced ASL Sign Recognition System

This repository contains an enhanced American Sign Language (ASL) recognition system that can detect signs in real-time and provide meaningful interpretations.

## Features

- **Comprehensive Sign Recognition**: Supports 250+ ASL signs including letters, numbers, gestures, and meaningful phrases
- **Real-time Detection**: Processes live camera feed to recognize signs instantly
- **Meaningful Interpretations**: Converts signs to meaningful text phrases (e.g., "This is a thumbs up sign meaning good job or approval!")
- **Advanced Feature Extraction**: Uses sophisticated geometric and statistical features for improved accuracy
- **Smart Smoothing**: Temporal smoothing to reduce noise and improve detection stability
- **Multiple Model Support**: Random Forest, SVM, and Neural Network models available
- **Text-to-Speech**: Integrated audio feedback for accessibility

## New Files Added

- `comprehensive_asl_training.py` - Enhanced training system with advanced features
- `comprehensive_real_time_asl.py` - Improved real-time detection with better accuracy
- `enhanced_asl_training.py` - Enhanced training with better preprocessing
- `enhanced_real_time_asl.py` - Enhanced real-time detection system
- `advanced_asl_training.py` - Advanced neural network training system
- `test_comprehensive_asl.py` - Test suite for the system

## Improved Detection Capabilities

The new system addresses the issues with live detection by implementing:

1. **Enhanced Feature Extraction**:
   - All inter-landmark distances
   - All possible angles between landmarks
   - Relative position features
   - Finger tip to palm distances
   - Finger joint angles
   - Hand shape features using cross products
   - Statistical features of landmark positions
   - Centroids of fingers

2. **Advanced Model Architecture**:
   - Random Forest with 300 estimators
   - Support Vector Machine with RBF kernel
   - Multi-layer Perceptron with 512-256-128 hidden layers

3. **Improved Real-time Processing**:
   - Hand position stability tracking
   - Advanced prediction smoothing
   - Confidence-based filtering
   - Reduced prediction cooldown

## Usage

### Training a New Model
```bash
python comprehensive_asl_training.py --mode camera --sign-name hello --num-samples 100 --model-type rf
```

### Real-time Detection
```bash
python comprehensive_real_time_asl.py
```

### Available Options
- Model types: `rf` (Random Forest), `svm` (Support Vector Machine), `mlp` (Multi-layer Perceptron)
- Use `--mode list` to see all available signs with meanings

## Key Improvements

1. **Better Feature Extraction**: 
   - 2000+ features compared to basic features in original system
   - Geometric relationships between all landmarks
   - Statistical properties of hand shapes

2. **Robust Detection**:
   - Position stability tracking to reduce noise
   - Advanced temporal smoothing
   - Confidence-based filtering

3. **Comprehensive Training**:
   - 254 pre-defined signs with meaningful interpretations
   - Custom sign addition capability
   - Multiple model options for different needs

4. **Real-time Performance**:
   - Optimized for live camera processing
   - Better frame rate and response time
   - Reduced false positive detection

## Training Tips

1. Ensure good lighting conditions
2. Keep your hands clearly visible in the frame
3. Position hands consistently for better recognition
4. Collect multiple samples from different angles for robust training

## Limitations

- Performance may vary based on lighting conditions
- Multiple hands in frame may affect detection
- Complex signs may require more training samples
- Background clutter can impact detection accuracy

## Dependencies

This system requires the same dependencies as the original project plus:
- scikit-learn for advanced ML algorithms
- MediaPipe for hand tracking
- OpenCV for image processing
- pyttsx3 for text-to-speech

## Performance Improvements

The enhanced system significantly improves upon the original in several ways:
- Better accuracy due to enhanced features
- More responsive real-time detection
- Reduced false positives
- Improved sign-to-meaning interpretation
- Better handling of complex gestures