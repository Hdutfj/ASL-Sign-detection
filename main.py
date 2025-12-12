#!/usr/bin/env python3
"""
Main entry point for the ASL to Text and Speech Translation System

This system captures video from the camera, recognizes ASL gestures in real-time,
converts them to text, and optionally speaks the translated text aloud.
"""

import subprocess
import sys
import os


def main():
    print("ASL to Text and Speech Translation System")
    print("Choose an option:")
    print("1. Train the model")
    print("2. Run real-time detection")
    print("3. Train and then run detection")
    print("4. Collect data for training")
    print("5. Evaluate model performance")

    choice = input("Enter your choice (1-5): ").strip()

    if choice == '1':
        # Train the model
        print("Starting model training...")
        subprocess.run([sys.executable, "train_model.py"], env=os.environ)
    elif choice == '2':
        # Run real-time detection
        print("Starting real-time detection...")
        subprocess.run([sys.executable, "stream_detection.py"], env=os.environ)
    elif choice == '3':
        # Train and then run detection
        print("Starting model training...")
        subprocess.run([sys.executable, "train_model.py"], env=os.environ)
        print("\nStarting real-time detection...")
        subprocess.run([sys.executable, "stream_detection.py"], env=os.environ)
    elif choice == '4':
        # Collect data
        print("Starting data collection...")
        subprocess.run([sys.executable, "collect_data.py"], env=os.environ)
    elif choice == '5':
        # Evaluate model
        print("Evaluating model performance...")
        subprocess.run([sys.executable, "evaluate_model.py"], env=os.environ)
    else:
        print("Invalid choice. Please select 1-5.")


if __name__ == "__main__":
    main()