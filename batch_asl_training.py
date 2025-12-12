"""
Batch ASL Sign Training System
This script allows you to train on hundreds of ASL signs automatically
"""
import cv2
import numpy as np
import os
import pickle
import time
from comprehensive_asl_training import ComprehensiveASLTrainer
from collections import OrderedDict


class BatchASLTrainer:
    """
    Batch trainer for multiple ASL signs
    """
    def __init__(self):
        self.trainer = ComprehensiveASLTrainer()
        self.data_directory = "data/asl_batch"
        os.makedirs(self.data_directory, exist_ok=True)
        
        # Comprehensive list of ASL signs to train based on your request
        self.signs_to_train = [
            # Basic Hand Gestures (1-20)
            'thumb_up',         # Thumbs Up
            'thumb_down',       # Thumbs Down
            'okay',             # OK Sign
            'peace',            # Peace Sign ✌️
            'fist',             # Fist ✊
            'stop',             # Open Palm (Stop) ✋
            'point_up',         # Pointing Up
            'point_down',       # Pointing Down
            'point_left',       # Pointing Left
            'point_right',      # Pointing Right
            'rock',             # Rock Sign (🤘)
            'call_me',          # Call Me Sign 🤙
            'victory',          # Victory Sign (V)
            'finger_heart',     # Finger Heart ❤️ (Korean style)

            # Numbers (15-20)
            'number_1',         # Number 1
            'number_2',         # Number 2
            'number_3',         # Number 3
            'number_4',         # Number 4
            'number_5',         # Number 5
            'number_6',         # Number 6

            # Finger & Small Movement Hand Signs (21–40)
            'finger_snap',      # Finger Snap
            'index_circle',     # Index Finger Circle
            'small_wave',       # Small Wave
            'big_wave',         # Big Wave
            'pinch',            # Pinch
            'pinch_open',       # Pinch Open
            'hand_twist',       # Hand Twist
            'wrist_rotate',     # Wrist Rotate
            'palm_up',          # Palm Up
            'palm_down',        # Palm Down
            'hand_raise',       # Hand Raise
            'hand_lower',       # Hand Lower
            'finger_tap',       # Finger Pointing (Tap)
            'finger_gun',       # Finger Gun
            'curved_hand',      # Curved Hand (C-shape)
            'l_hand',           # L Hand Sign (like 'L')
            'ily',              # ILY Sign (ASL I Love You 🤟)
            'flat_o',           # Flat-O Shape
            'claw_hand',        # Claw Hand
            'hook_finger',      # Hook Finger

            # Two-Hand Static Gestures (41–60)
            'two_hand_open',    # Two-Hand Open Palms
            'two_hand_fist',    # Two-Hand Closed Fists
            'two_hand_prayer',  # Two-Hand Prayer Pose
            'two_hand_clap',    # Two-Hand Clap (Static)
            'two_hand_spread',  # Two-Hand Spread Open
            'two_hand_circle',  # Two-Hand Circle (right over left)
            'two_hand_box',     # Two-Hand Box Shape
            'two_hand_triangle',# Two-Hand Triangle Shape
            'two_hand_heart',   # Two-Hand Heart Shape ❤️
            'two_hand_curve',   # Two-Hand Curve (C-shape both hands)
            'two_hand_pinch',   # Two-Hand Pinch
            'two_hand_sym_up',  # Two-Hand Symmetric Up
            'two_hand_sym_down',# Two-Hand Symmetric Down
            'two_hand_cross',   # Two-Hand Cross (X)
            'two_hand_interlock',# Two-Hand Fingers Interlocked
            'two_hand_wave',    # Two-Hand Wave (static)
            'two_hand_push',    # Two-Hand Push Forward
            'two_hand_pull',    # Two-Hand Pull Back
            'two_hand_frame',   # Two-Hand "Frame" (L + backwards L)
            'two_hand_stop'     # Two-Hand "Stop" (both palms forward)
        ]

        # Add meanings for the new signs to the trainer's predefined meanings
        new_meanings = {
            'thumb_up': 'Thumbs Up - Good job! / Excellent! / Approval!',
            'thumb_down': 'Thumbs Down - Disapproval! / Not good! / No!',
            'call_me': 'Call Me Sign - Call me! / Ring me! / Phone!',
            'number_1': 'Number 1.',
            'number_2': 'Number 2.',
            'number_3': 'Number 3.',
            'number_4': 'Number 4.',
            'number_5': 'Number 5.',
            'number_6': 'Number 6.',
            'finger_snap': 'Finger Snap - Snap! / Attention! / Make noise!',
            'index_circle': 'Index Finger Circle - OK! / Good! / Perfect!',
            'small_wave': 'Small Wave - Small greeting wave! / Tiny wave!',
            'big_wave': 'Big Wave - Big greeting wave! / Large wave!',
            'pinch': 'Pinch - Pinch! / Small amount! / Squeeze!',
            'pinch_open': 'Pinch Open - Pinch and open! / Open pinch!',
            'hand_twist': 'Hand Twist - Twist hand! / Rotate hand!',
            'wrist_rotate': 'Wrist Rotate - Rotate wrist! / Wrist movement!',
            'palm_up': 'Palm Up - Palm up! / Up! / Show palm!',
            'palm_down': 'Palm Down - Palm down! / Down! / Lower palm!',
            'hand_raise': 'Hand Raise - Raise hand! / Lift hand up!',
            'hand_lower': 'Hand Lower - Lower hand! / Put hand down!',
            'finger_tap': 'Finger Tap - Tap finger! / Tap gesture!',
            'finger_gun': 'Finger Gun - Finger gun! / Point finger like gun!',
            'curved_hand': 'Curved Hand - C-shaped hand! / Curved hand shape!',
            'l_hand': 'L Hand - L-shaped hand! / Hand in L shape!',
            'ily': 'ILY Sign - I Love You! / ASL I Love You gesture!',
            'flat_o': 'Flat O - Flat O shape! / Open hand!',
            'claw_hand': 'Claw Hand - Claw hand! / Curved fingers like claw!',
            'hook_finger': 'Hook Finger - Hook finger! / Curved finger!',
            'two_hand_open': 'Two Hand Open - Two open palms! / Both hands open!',
            'two_hand_fist': 'Two Hand Fist - Two closed fists! / Both hands closed!',
            'two_hand_prayer': 'Two Hand Prayer - Prayer pose! / Hands together!',
            'two_hand_clap': 'Two Hand Clap - Static clap! / Two hands together!',
            'two_hand_spread': 'Two Hand Spread - Two hands spread open! / Spread out!',
            'two_hand_circle': 'Two Hand Circle - Two hands in circle! / Circular shape!',
            'two_hand_box': 'Two Hand Box - Box shape with two hands! / Square shape!',
            'two_hand_triangle': 'Two Hand Triangle - Triangle with two hands! / Triangular shape!',
            'two_hand_heart': 'Two Hand Heart - Two hands making heart! / Heart shape!',
            'two_hand_curve': 'Two Hand Curve - Two C-shaped hands! / Curved shape!',
            'two_hand_pinch': 'Two Hand Pinch - Two hand pinch! / Both hands pinching!',
            'two_hand_sym_up': 'Two Hand Sym Up - Both hands symmetric up! / Up gesture!',
            'two_hand_sym_down': 'Two Hand Sym Down - Both hands symmetric down! / Down gesture!',
            'two_hand_cross': 'Two Hand Cross - Two hands crossed! / Crossed X!',
            'two_hand_interlock': 'Two Hand Interlock - Fingers interlocked! / Linked!',
            'two_hand_wave': 'Two Hand Wave - Two hand wave gesture! / Wave with both!',
            'two_hand_push': 'Two Hand Push - Push with two hands! / Push forward!',
            'two_hand_pull': 'Two Hand Pull - Pull with two hands! / Pull back!',
            'two_hand_frame': 'Two Hand Frame - Frame with two hands! / L shape frame!',
            'two_hand_stop': 'Two Hand Stop - Stop with both palms! / Stop gesture!'
        }

        # Update the trainer's predefined meanings with the new ones
        self.trainer.predefined_meanings.update(new_meanings)

    def collect_data_for_sign_batch(self, sign_name, num_samples=50):
        """
        Collect data for a specific sign in batch mode with automatic progression
        """
        print(f"\nCollecting data for sign: {sign_name}")
        print(f"Meaning: {self.trainer.predefined_meanings.get(sign_name, sign_name)}")
        print(f"Collecting {num_samples} samples...")
        print("Position your hand in the sign. Data collection starts immediately.")
        print("Press 'q' to quit early if needed.")

        cap = cv2.VideoCapture(0)

        # Initialize MediaPipe Hands
        import mediapipe as mp
        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.7
        )

        features = []
        labels = []
        sample_count = 0
        max_wait_time = 0  # We'll use a simple frame counter instead of waiting for space

        print("Starting data collection...")

        frame_counter = 0
        samples_collected_this_frame = 0  # To avoid collecting too many samples per frame

        while sample_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            # Show instructions on frame
            cv2.putText(frame, f"Sign: {sign_name}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Collecting: {sample_count}/{num_samples}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, "Position your hand in the sign", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, "Press 'q' to quit", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)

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
                    features_vector = self.trainer.extract_advanced_features(hand_landmarks_list)

                    if len(features_vector) > 0 and samples_collected_this_frame == 0:
                        # Get label index
                        if sign_name not in self.trainer.label_map:
                            idx = len(self.trainer.label_map)
                            self.trainer.label_map[sign_name] = idx
                            self.trainer.reverse_label_map[idx] = sign_name
                            # Set meaning for this sign
                            self.trainer.meaning_map[idx] = self.trainer.predefined_meanings.get(sign_name, sign_name)

                        label_idx = self.trainer.label_map[sign_name]
                        features.append(features_vector)
                        labels.append(label_idx)
                        sample_count += 1
                        samples_collected_this_frame = 1  # Only collect one sample per frame

                        # Show progress
                        if sample_count % 10 == 0:
                            print(f"Collected {sample_count}/{num_samples} samples for {sign_name}")

                        hand_detected = True
                    elif len(features_vector) == 0:
                        print("Could not extract features, please reposition hand.")
            else:
                cv2.putText(frame, "NO HAND DETECTED", (frame.shape[1]//2 - 100, frame.shape[0]//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow('Collecting ASL Sign Data', frame)

            # Reset samples_per_frame counter after displaying frame
            if frame_counter % 2 == 0:  # Collect sample every other frame to prevent duplicates
                samples_collected_this_frame = 0
            frame_counter += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Early termination requested by user.")
                break

        # Release resources
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

        print(f"Completed collection for {sign_name}: {len(features)} samples")
        return features, labels

    def train_batch_of_signs(self, signs_list, samples_per_sign=50):
        """
        Train a batch of signs automatically
        """
        print(f"Starting batch training for {len(signs_list)} signs...")
        print(f"Collecting {samples_per_sign} samples per sign")
        
        all_features = []
        all_labels = []
        
        successful_signs = []
        failed_signs = []
        
        for i, sign_name in enumerate(signs_list):
            print(f"\n[{i+1}/{len(signs_list)}] Training: {sign_name}")
            
            try:
                features, labels = self.collect_data_for_sign_batch(sign_name, samples_per_sign)
                
                if len(features) > 0:
                    all_features.extend(features)
                    all_labels.extend(labels)
                    successful_signs.append(sign_name)
                    print(f"✓ Successfully collected data for {sign_name}")
                else:
                    failed_signs.append(sign_name)
                    print(f"✗ Failed to collect data for {sign_name}")
                
                # Small pause between signs to allow user to rest
                time.sleep(2)
                
            except Exception as e:
                print(f"✗ Error processing {sign_name}: {e}")
                failed_signs.append(sign_name)
        
        print(f"\nData collection completed!")
        print(f"Successful: {len(successful_signs)} signs")
        print(f"Failed: {len(failed_signs)} signs")
        
        if failed_signs:
            print(f"Failed signs: {failed_signs}")
        
        if len(all_features) > 0:
            print(f"Total samples collected: {len(all_features)}")

            # Convert to numpy arrays
            X = np.array(all_features, dtype=np.float32)
            y = np.array(all_labels, dtype=np.int32)

            # Train the model
            print("Training the comprehensive model...")
            accuracy = self.trainer.train_model(X, y)

            # Save the trained model as comprehensive_asl_model.pkl
            os.makedirs("models", exist_ok=True)
            self.trainer.save_model("models/comprehensive_asl_model.pkl")

            print(f"Batch training completed with accuracy: {accuracy:.2f}")
            return True
        else:
            print("No data was collected. Training failed.")
            return False

    def train_subset_of_signs(self, start_index=0, end_index=50, samples_per_sign=50):
        """
        Train a subset of signs (useful for testing or when limited time)
        """
        subset = self.signs_to_train[start_index:end_index]
        print(f"Training subset: signs {start_index} to {end_index} ({len(subset)} signs)")
        return self.train_batch_of_signs(subset, samples_per_sign)

    def get_available_signs(self):
        """
        Return the list of available signs
        """
        return self.signs_to_train


def main():
    print("Batch ASL Sign Training System")
    print("="*40)
    
    batch_trainer = BatchASLTrainer()
    
    print(f"Total available signs: {len(batch_trainer.get_available_signs())}")
    print("This system can train up to 250+ ASL signs automatically")
    print("\nOptions:")
    print("1. Train all signs (comprehensive but time-consuming)")
    print("2. Train a subset of signs (e.g., first 50)")
    print("3. Train custom range of signs")
    print("4. Show available signs")
    
    choice = input("\nEnter your choice (1/2/3/4): ").strip()
    
    if choice == '1':
        # Train all signs
        confirm = input(f"Training ALL {len(batch_trainer.get_available_signs())} signs. This will take significant time. Continue? (y/N): ")
        if confirm.lower() == 'y':
            samples = int(input("Samples per sign (default 50): ") or "50")
            batch_trainer.train_batch_of_signs(batch_trainer.get_available_signs(), samples)
    elif choice == '2':
        # Train first 50 signs
        num_signs = int(input("Number of signs to train (default 50): ") or "50")
        samples = int(input("Samples per sign (default 50): ") or "50")
        batch_trainer.train_batch_of_signs(batch_trainer.get_available_signs()[:num_signs], samples)
    elif choice == '3':
        # Train custom range
        start = int(input("Start index (default 0): ") or "0")
        end = int(input("End index (default 50): ") or "50")
        samples = int(input("Samples per sign (default 50): ") or "50")
        batch_trainer.train_subset_of_signs(start, end, samples)
    elif choice == '4':
        # Show available signs
        signs = batch_trainer.get_available_signs()
        print("\nAvailable ASL Signs:")
        print("="*30)
        for i, sign in enumerate(signs):
            category = "Alphabet" if len(sign) == 1 and sign.isalpha() else "Other"
            meaning = batch_trainer.trainer.predefined_meanings.get(sign, "")
            print(f"{i+1:3d}. {sign:20s} - {meaning}")
        print(f"\nTotal: {len(signs)} signs")
    else:
        print("Invalid choice.")


if __name__ == "__main__":
    main()