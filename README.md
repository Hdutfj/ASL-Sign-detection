# ASL Sign Recognition System

This project provides a real-time American Sign Language (ASL) recognition system that can detect ASL signs and display their meaningful text interpretations.

## Features

- Real-time detection of ASL signs from camera feed
- Conversion of signs to meaningful English text
- Text-to-speech output for detected signs
- Training system for custom ASL signs and meanings
- Support for both individual letters and complete signs

## File Structure

- `train_asl_signs.py` - Training script for ASL signs with meaning recognition
- `real_time_asl_meaning.py` - Real-time sign meaning detection system
- `stream_detection.py` - Enhanced streaming system with meaning detection
- `train_model.py` - Original training system (enhanced with meaning support)
- `text_converter.py` - Text conversion and phrase detection utilities
- `utils.py` - Hand landmark processing utilities

## Requirements

- Python 3.7+
- OpenCV
- MediaPipe
- scikit-learn
- NumPy
- Pyttsx3

## Usage

### 1. Training a New Model with Sign Meanings

To train a model that recognizes complete ASL signs and their meanings:

```bash
python train_asl_signs.py
```

Choose option `1` to collect data from camera for specific signs, or option `2` to load an image dataset.

### 2. Real-time Sign Meaning Detection

To run real-time detection that shows sign meanings:

```bash
python real_time_asl_meaning.py
```

This will:
- Display the recognized sign label on screen
- Show the meaningful text interpretation
- Provide text-to-speech output

### 3. Enhanced Streaming System

To use the enhanced streaming system:

```bash
python stream_detection.py
```

This system combines both individual letter recognition and meaningful phrase detection.

## Training Data Structure

For training with an image dataset, organize your data as:

```
data/asl_signs/
├── hello/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── thank_you/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── i_love_you/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── ...
```

Each subdirectory represents a different ASL sign with corresponding images.

## Predefined Meanings

The system comes with predefined meanings for common ASL signs:

- `hello` → "Hello!"
- `thank_you` → "Thank you."
- `please` → "Please."
- `i_love_you` → "I love you."
- And more...

## Customizing Sign Meanings

To add or modify sign meanings, you can update the `predefined_meanings` dictionary in `train_asl_signs.py` or add new entries to the `phrase_meanings` in `text_converter.py`.

## Model Output

The system outputs two pieces of information:
1. **Sign Label**: The recognized ASL sign (e.g., "hello", "A", "i_love_you")
2. **Meaning**: The meaningful text interpretation (e.g., "Hello!", "A", "I love you.")

## Camera Setup

For best results:
- Ensure good lighting on your hands
- Keep your hands clearly visible in the camera frame
- Minimize background clutter
- Position your hands in the center of the frame