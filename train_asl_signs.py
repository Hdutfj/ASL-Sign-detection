"""
Training script for ASL signs with meaningful text interpretations.
This script allows training on complete ASL signs (not just letters) and maps them to their meanings.
"""
import cv2
import numpy as np
import os
import pickle
import sys
import argparse
import yaml
from utils import HandLandmarkProcessor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


class ASLSignTrainer:
    """
    Trainer for ASL signs that maps gestures directly to their meaningful text interpretations
    """
    def __init__(self):
        self.processor = HandLandmarkProcessor()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_map = {}
        self.reverse_label_map = {}
        self.meaning_map = {}  # Maps label indices to their meaningful text
        self.is_trained = False
        
        # Comprehensive ASL sign meanings
        self.predefined_meanings = {
            # Basic alphabet
            'a': 'A', 'b': 'B', 'c': 'C', 'd': 'D', 'e': 'E',
            'f': 'F', 'g': 'G', 'h': 'H', 'i': 'I', 'j': 'J',
            'k': 'K', 'l': 'L', 'm': 'M', 'n': 'N', 'o': 'O',
            'p': 'P', 'q': 'Q', 'r': 'R', 's': 'S', 't': 'T',
            'u': 'U', 'v': 'V', 'w': 'W', 'x': 'X', 'y': 'Y', 'z': 'Z',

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

            # Body parts
            'head': 'Head.',
            'face': 'Face.',
            'eye': 'Eye.',
            'eyes': 'Eyes.',
            'ear': 'Ear.',
            'ears': 'Ears.',
            'nose': 'Nose.',
            'mouth': 'Mouth.',
            'teeth': 'Teeth.',
            'tongue': 'Tongue.',
            'hair': 'Hair.',
            'hand': 'Hand.',
            'hands': 'Hands.',
            'arm': 'Arm.',
            'arms': 'Arms.',
            'leg': 'Leg.',
            'legs': 'Legs.',
            'foot': 'Foot.',
            'feet': 'Feet.',
            'body': 'Body.',
            'heart': 'Heart.',
            'back': 'Back.',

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
            'first': 'First.',
            'second': 'Second.',
            'third': 'Third.',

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

            # Clothing
            'clothes': 'Clothes.',
            'shirt': 'Shirt.',
            'pants': 'Pants.',
            'dress': 'Dress.',
            'shoes': 'Shoes.',
            'hat': 'Hat.',
            'coat': 'Coat.',
            'jacket': 'Jacket.',
            'socks': 'Socks.',
            'underwear': 'Underwear.',
            'jewelry': 'Jewelry.',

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

            # Special phrases
            'i_love_you': 'I love you.',
            'i_need': 'I need.',
            'i_want': 'I want.',
            'i_like': 'I like.',
            'i_dont_like': "I don't like.",
            'i_understand': 'I understand.',
            'i_dont_understand': "I don't understand.",
            'more': 'More.',
            'less': 'Less.',
            'same': 'Same.',
            'different': 'Different.',
            'beautiful': 'Beautiful.',
            'ugly': 'Ugly.',
            'clean': 'Clean.',
            'dirty': 'Dirty.',
            'ready': 'Ready.',
            'not_ready': 'Not ready.',
            'ready_to_go': 'Ready to go.',
            'tired_of_waiting': 'Tired of waiting.',
            'hurry_up': 'Hurry up.',
            'be_careful': 'Be careful.',
            'welcome': 'Welcome.',
            'congratulations': 'Congratulations!',
            'good_luck': 'Good luck!',
            'get_well_soon': 'Get well soon.',
            'happy_birthday': 'Happy birthday!',
            'merry_christmas': 'Merry Christmas!',
            'happy_new_year': 'Happy New Year!',
            'good_job': 'Good job!',
            'well_done': 'Well done!',
            'try_again': 'Try again.',
            'good_idea': 'Good idea!',
            'bad_idea': 'Bad idea!',
            'interesting': 'Interesting.',
            'boring': 'Boring.',
            'funny': 'Funny.',
            'serious': 'Serious.',
            'important': 'Important.',
            'not_important': 'Not important.',
            'possible': 'Possible.',
            'impossible': 'Impossible.',
            'difficult': 'Difficult.',
            'easy': 'Easy.',
            'safe': 'Safe.',
            'dangerous': 'Dangerous.',
            'healthy': 'Healthy.',
            'unhealthy': 'Unhealthy.',
            'expensive': 'Expensive.',
            'cheap': 'Cheap.',
            'right': 'Right.',
            'wrong': 'Wrong.',
            'correct': 'Correct.',
            'incorrect': 'Incorrect.',
            'true': 'True.',
            'false': 'False.',
            'agree': 'Agree.',
            'disagree': 'Disagree.',
            'maybe': 'Maybe.',
            'certainly': 'Certainly.',
            'of_course': 'Of course.',
            'without_doubt': 'Without doubt.',
            'in_fact': 'In fact.',
            'exactly': 'Exactly.',
            'almost': 'Almost.',
            'nearly': 'Nearly.',
            'very': 'Very.',
            'so': 'So.',
            'quite': 'Quite.',
            'really': 'Really.',
            'truly': 'Truly.',
            'completely': 'Completely.',
            'totally': 'Totally.',
            'partly': 'Partly.',
            'partially': 'Partially.',
            'mostly': 'Mostly.',
            'sometimes': 'Sometimes.',
            'often': 'Often.',
            'usually': 'Usually.',
            'always': 'Always.',
            'never': 'Never.',
            'again': 'Again.',
            'anymore': 'Anymore.',
            'still': 'Still.',
            'already': 'Already.',
            'just': 'Just.',
            'even': 'Even.',
            'only': 'Only.',
            'also': 'Also.',
            'too': 'Too.',
            'either': 'Either.',
            'neither': 'Neither.',
            'both': 'Both.',
            'all': 'All.',
            'none': 'None.',
            'some': 'Some.',
            'any': 'Any.',
            'each': 'Each.',
            'every': 'Every.',
            'other': 'Other.',
            'another': 'Another.',
            'same': 'Same.',
            'similar': 'Similar.',
            'equal': 'Equal.',
            'balance': 'Balance.',
            'match': 'Match.',
            'pair': 'Pair.',
            'group': 'Group.',
            'team': 'Team.',
            'together': 'Together.',
            'separate': 'Separate.',
            'apart': 'Apart.',
            'far': 'Far.',
            'near': 'Near.',
            'here': 'Here.',
            'there': 'There.',
            'where': 'Where?',
            'when': 'When?',
            'why': 'Why?',
            'what': 'What?',
            'how': 'How?',
            'who': 'Who?',
            'which': 'Which?',
            'whose': 'Whose?',
            'whom': 'Whom?',
            'because': 'Because.',
            'but': 'But.',
            'and': 'And.',
            'or': 'Or.',
            'if': 'If.',
            'whether': 'Whether.',
            'than': 'Than.',
            'as': 'As.',
            'like': 'Like.',
            'about': 'About.',
            'with': 'With.',
            'without': 'Without.',
            'for': 'For.',
            'from': 'From.',
            'to': 'To.',
            'at': 'At.',
            'in': 'In.',
            'on': 'On.',
            'under': 'Under.',
            'over': 'Over.',
            'above': 'Above.',
            'below': 'Below.',
            'between': 'Between.',
            'among': 'Among.',
            'inside': 'Inside.',
            'outside': 'Outside.',
            'front': 'Front.',
            'back': 'Back.',
            'side': 'Side.',
            'middle': 'Middle.',
            'center': 'Center.',
            'top': 'Top.',
            'bottom': 'Bottom.',
            'left': 'Left.',
            'right': 'Right.',
            'up': 'Up.',
            'down': 'Down.',
            'forward': 'Forward.',
            'backward': 'Backward.',
        }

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

        while sample_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break

            # Show instructions on frame
            cv2.putText(frame, f"Sign: {sign_label} - Collecting {sample_count}/{num_samples}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Press SPACE to capture, 'q' to quit", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 100), 2, cv2.LINE_AA)

            # Extract hand landmarks
            hand_landmarks_list = self.processor.get_hand_landmarks(frame)

            # Draw landmarks if found
            if hand_landmarks_list:
                # Use first hand detected
                hand_landmarks = hand_landmarks_list[0]
                
                # Draw landmarks on the frame
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.processor.hands.process(image_rgb)
                frame = self.processor.draw_landmarks_on_image(frame, results)

            cv2.imshow('Collecting ASL Sign Data', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space to capture
                if hand_landmarks_list:
                    # Process first hand detected
                    hand_landmarks = hand_landmarks_list[0]
                    
                    # Normalize landmarks
                    normalized_landmarks = self.processor.normalize_landmarks(hand_landmarks)
                    # Extract features
                    features_vector = self.processor.extract_features(normalized_landmarks)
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
                    print("No hand detected. Please position your hand in the frame.")
            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        
        return np.array(features, dtype=object), np.array(labels)

    def load_image_dataset(self, data_dir="data/asl"):
        """
        Load a dataset of ASL signs from image files organized in directories
        Expected structures:
        1. data_dir/sign_name/*.jpg (simple structure)
        2. data_dir/{train|valid|test}/images/*.jpg (like Roboflow structure)
        """
        features = []
        labels = []

        # If the provided path doesn't exist, try common alternate folder names
        if not os.path.exists(data_dir):
            alt = "data/asl_signs"
            if os.path.exists(alt):
                print(f"Provided data dir '{data_dir}' not found; using '{alt}' instead.")
                data_dir = alt
            else:
                print(f"Data directory {data_dir} does not exist.")
                return np.array(features, dtype=object), np.array(labels)

        # Check if this is a Roboflow-style directory structure (train/valid/test/images)
        subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]

        # If it contains train/valid/test dirs like a Roboflow dataset
        if {'train', 'valid', 'test'}.issubset(set(subdirs)):
            print("Detected Roboflow-style dataset structure (with train/valid/test splits)")

            # Handle each split directory (train, valid, test) as one combined dataset
            for split_name in ['train', 'valid', 'test']:
                split_path = os.path.join(data_dir, split_name)

                # Look for images in images subfolder
                images_path = os.path.join(split_path, 'images')

                if os.path.exists(images_path):
                    print(f"Processing {split_name} split...")

                    # Get all image files from images subdirectory
                    img_files = [f for f in os.listdir(images_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
                    print(f"Found {len(img_files)} images in {split_name}/images")

                    # Use the data.yaml to get the class names for mapping
                    data_yaml_path = os.path.join(data_dir, 'data.yaml')
                    label_map_by_number = {}
                    if os.path.exists(data_yaml_path):
                        import yaml
                        with open(data_yaml_path, 'r') as f:
                            yaml_data = yaml.safe_load(f)

                        # Map numeric indices to sign names
                        for idx, name in enumerate(yaml_data.get('names', [])):
                            # Convert uppercase names to lowercase for consistency
                            label_map_by_number[str(idx)] = name.lower()

                    # Use MediaPipe in static image mode for batch image processing
                    with self.processor.mp_hands.Hands(
                        static_image_mode=True,
                        max_num_hands=2,
                        min_detection_confidence=0.5
                    ) as local_hands:
                        processed = 0
                        total_for_split = len(img_files)
                        for img_file in img_files:
                            img_path = os.path.join(images_path, img_file)

                            # Extract sign name from filename if it follows format like "A-1.jpg", "B-2.jpg", etc.
                            # Or from label files if available
                            sign_name = self.extract_sign_name_from_filename(img_file, label_map_by_number)

                            # Add to label maps
                            if sign_name not in self.label_map:
                                label_idx = len(self.label_map)
                                self.label_map[sign_name] = label_idx
                                self.reverse_label_map[label_idx] = sign_name
                                # Set meaning for this sign
                                self.meaning_map[label_idx] = self.predefined_meanings.get(sign_name, sign_name)

                            label_idx = self.label_map[sign_name]

                            image = cv2.imread(img_path)
                            if image is None:
                                continue

                            # Convert and process image with local static-mode hands
                            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                            results = local_hands.process(image_rgb)

                            hand_landmarks_list = []
                            if results and results.multi_hand_landmarks:
                                for hand_landmarks in results.multi_hand_landmarks:
                                    hand_data = []
                                    for landmark in hand_landmarks.landmark:
                                        hand_data.append([landmark.x, landmark.y, landmark.z])
                                    hand_landmarks_list.append(hand_data)

                            if hand_landmarks_list:
                                hand_landmarks = hand_landmarks_list[0]
                                normalized_landmarks = self.processor.normalize_landmarks(hand_landmarks)
                                features_vector = self.processor.extract_features(normalized_landmarks)
                                if len(features_vector) > 0:
                                    features.append(features_vector)
                                    labels.append(label_idx)

                            processed += 1
                            if processed % 50 == 0:
                                print(f"Processed {processed}/{total_for_split} images for {split_name} split")

                        print(f"Finished processing {split_name} split: extracted {len(features)} total samples so far")
                else:
                    print(f"No images found in {images_path}")
        else:
            # Old behavior: Direct sign category directories
            sign_categories = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
            print(f"Found {len(sign_categories)} sign categories: {sign_categories}")

            for idx, sign_name in enumerate(sign_categories):
                sign_path = os.path.join(data_dir, sign_name)

                # Add to label maps
                if sign_name not in self.label_map:
                    label_idx = len(self.label_map)
                    self.label_map[sign_name] = label_idx
                    self.reverse_label_map[label_idx] = sign_name
                    # Set meaning for this sign
                    self.meaning_map[label_idx] = self.predefined_meanings.get(sign_name, sign_name)

                label_idx = self.label_map[sign_name]

                # Process each image in the category
                img_files = [f for f in os.listdir(sign_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
                print(f"  '{sign_name}': {len(img_files)} image files found")

                if len(img_files) == 0:
                    continue

                # Use MediaPipe in static image mode for batch image processing (faster and avoids tracking state)
                with self.processor.mp_hands.Hands(
                    static_image_mode=True,
                    max_num_hands=2,
                    min_detection_confidence=0.5
                ) as local_hands:
                    processed = 0
                    total_for_sign = len(img_files)
                    for img_file in img_files:
                        img_path = os.path.join(sign_path, img_file)
                        image = cv2.imread(img_path)

                        if image is None:
                            continue

                        # Convert and process image with local static-mode hands
                        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        results = local_hands.process(image_rgb)

                        hand_landmarks_list = []
                        if results and results.multi_hand_landmarks:
                            for hand_landmarks in results.multi_hand_landmarks:
                                hand_data = []
                                for landmark in hand_landmarks.landmark:
                                    hand_data.append([landmark.x, landmark.y, landmark.z])
                                hand_landmarks_list.append(hand_data)

                        if hand_landmarks_list:
                            hand_landmarks = hand_landmarks_list[0]
                            normalized_landmarks = self.processor.normalize_landmarks(hand_landmarks)
                            features_vector = self.processor.extract_features(normalized_landmarks)
                            if len(features_vector) > 0:
                                features.append(features_vector)
                                labels.append(label_idx)

                        processed += 1
                        if processed % 50 == 0:
                            print(f"Processed {processed}/{total_for_sign} images for sign '{sign_name}'")

                    print(f"Finished processing sign '{sign_name}': extracted {len(features)} total samples so far")

        print(f"Loaded {len(features)} samples from {len(self.label_map)} sign categories")
        return np.array(features, dtype=object), np.array(labels)

    def extract_sign_name_from_filename(self, filename, label_map_by_number):
        """
        Extract sign name from filename using various strategies:
        1. From Roboflow naming convention: 1_jpg.rf.10cbe475961e20e9a8eba03beffa5199.jpg
        2. From YAML mapping if possible
        3. From common filename patterns like 'A-1.jpg', 'B_2.jpg', etc.
        4. Fallback to generic naming
        """
        # Convert filename to lowercase for processing
        name_part = os.path.splitext(filename)[0].lower()

        # Strategy 1: Handle Roboflow naming convention like "1_jpg.rf.10cbe475961e20e9a8eba03beffa5199"
        # or "J2_jpg.rf.22a5bd1cc4cbcf5823c03764ce5f8f7b"
        import re
        match = re.match(r'^(\d+|j\d+)_jpg', name_part)
        if match:
            sign_number = match.group(1)
            # Convert number to letter (1 -> a, 2 -> b, etc.)
            if sign_number.startswith('j'):
                # Handle J<number> pattern - map to 'j'
                return 'j'
            elif sign_number.isdigit():
                # Convert number to letter: 1->a, 2->b, ..., 26->z
                num = int(sign_number)
                if 1 <= num <= 26:
                    letter = chr(ord('a') + num - 1)
                    if letter in self.predefined_meanings:
                        return letter

        # Strategy 2: If we have a label map from YAML, try to use image ID from filename
        for num_str, sign_name in label_map_by_number.items():
            if num_str in name_part:
                return sign_name

        # Strategy 3: Try to extract sign letter from common patterns (e.g. A-1.jpg, B-2.jpg, etc.)
        # Pattern like "A-1", "B_2", "letter-1", etc.
        match = re.search(r'^([a-z])[-_]', name_part)
        if match:
            sign_char = match.group(1)
            if sign_char in self.predefined_meanings:
                return sign_char

        # Pattern like "A1", "A2" in the form of letter followed by numbers
        match = re.search(r'^([a-z])\d+', name_part)
        if match:
            sign_char = match.group(1)
            if sign_char in self.predefined_meanings:
                return sign_char

        # Strategy 4: Check if filename starts with a known sign name
        for sign_name in self.predefined_meanings.keys():
            if name_part.startswith(sign_name.lower()):
                return sign_name

        # Strategy 5: Generic fallback using the first alphabetic character found
        match = re.search(r'([a-z])', name_part)
        if match:
            sign_char = match.group(1)
            if sign_char in self.predefined_meanings:
                return sign_char

        # Fallback: return a generic name
        return 'unknown'

    def train_model(self, X, y):
        """
        Train the ASL sign recognition model
        """
        if len(X) == 0:
            raise ValueError("No training data available")

        print(f"Training model with {len(X)} samples...")

        # Split data into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train the model
        self.model.fit(X_train.tolist(), y_train)

        # Validate the model
        y_pred = self.model.predict(X_val.tolist())
        accuracy = accuracy_score(y_val, y_pred)

        print(f"Model trained with validation accuracy: {accuracy:.2f}")

        # Generate detailed classification report
        target_names = [self.reverse_label_map[i] for i in sorted(self.reverse_label_map.keys())]
        if len(target_names) > 1:  # Only show classification report if we have multiple classes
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

        # Normalize landmarks
        normalized_landmarks = self.processor.normalize_landmarks(landmarks)

        # Extract features
        features_vector = self.processor.extract_features(normalized_landmarks)

        # Predict
        prediction = self.model.predict([features_vector])[0]
        confidence = max(self.model.predict_proba([features_vector])[0])

        sign_label = self.reverse_label_map[prediction]
        sign_meaning = self.meaning_map[prediction]

        return sign_label, sign_meaning, confidence

    def save_model(self, filepath):
        """
        Save the trained model with sign meanings
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        model_data = {
            'model': self.model,
            'label_map': self.label_map,
            'reverse_label_map': self.reverse_label_map,
            'meaning_map': self.meaning_map,  # Include the meaning map
            'is_trained': self.is_trained
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"ASL sign model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a trained ASL sign model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.label_map = model_data['label_map']
        self.reverse_label_map = model_data['reverse_label_map']
        # Load meaning map - use .get to maintain compatibility with older models
        self.meaning_map = model_data.get('meaning_map', {})
        self.is_trained = model_data['is_trained']

        print(f"ASL sign model loaded from {filepath}")


def parse_arguments():
    parser = argparse.ArgumentParser(description='ASL Sign Training System')
    parser.add_argument('--mode', '-m', choices=['camera', 'dataset', 'load', 'view'],
                        default='dataset', help='Operation mode: camera, dataset, load, view')
    parser.add_argument('--data-path', '-d', default='data/asl',
                        help='Path to dataset directory (for dataset mode)')
    parser.add_argument('--sign-name', '-s',
                        help='Name of the sign to collect (for camera mode)')
    parser.add_argument('--num-samples', '-n', type=int, default=100,
                        help='Number of samples to collect (for camera mode)')
    parser.add_argument('--model-path', default='models/asl_sign_meaning_model.pkl',
                        help='Path to model file (for load mode)')

    return parser.parse_args()


def main():
    args = parse_arguments()

    if args.mode == 'view':
        # Show available signs and meanings
        trainer = ASLSignTrainer()
        print("\nAvailable ASL Signs and Their Meanings:")
        print("="*50)

        # Group signs by category
        categories = {
            'Alphabet': [k for k in trainer.predefined_meanings.keys() if len(k) == 1 and k.isalpha()],
            'Greetings': [k for k in trainer.predefined_meanings.keys() if 'hello' in k or 'good' in k or k in ['bye', 'hi']],
            'Common Expressions': [k for k in trainer.predefined_meanings.keys() if k in ['yes', 'no', 'please', 'thank_you', 'sorry', 'help', 'stop', 'wait']],
            'Family': [k for k in trainer.predefined_meanings.keys() if any(fam in k for fam in ['mother', 'father', 'mom', 'dad', 'family', 'brother', 'sister', 'child'])],
            'Food & Drinks': [k for k in trainer.predefined_meanings.keys() if any(food in k for food in ['food', 'eat', 'drink', 'water', 'milk', 'coffee', 'tea', 'bread', 'fruit', 'apple'])],
            'Body Parts': [k for k in trainer.predefined_meanings.keys() if any(body in k for body in ['head', 'face', 'eye', 'ear', 'nose', 'mouth', 'hand', 'arm', 'leg'])],
            'Time': [k for k in trainer.predefined_meanings.keys() if any(time in k for time in ['time', 'morning', 'evening', 'night', 'today', 'tomorrow', 'yesterday'])],
            'Colors': [k for k in trainer.predefined_meanings.keys() if k in ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown', 'black', 'white', 'gray']],
            'Numbers': [k for k in trainer.predefined_meanings.keys() if any(num in k for num in ['one', 'two', 'three', 'four', 'five', 'ten', 'hundred', 'thousand'])],
            'Animals': [k for k in trainer.predefined_meanings.keys() if any(animal in k for animal in ['dog', 'cat', 'bird', 'fish', 'horse', 'cow', 'pig'])],
            'Others': [k for k in trainer.predefined_meanings.keys() if k not in sum([v for k, v in locals().items() if k.endswith('_signs')], []) and len(k) > 1]
        }

        for category, signs in categories.items():
            if signs:
                print(f"\n{category}:")
                for sign in sorted(signs):
                    meaning = trainer.predefined_meanings[sign]
                    print(f"  - {sign}: {meaning}")

        print(f"\nTotal signs in database: {len(trainer.predefined_meanings)}")
        return

    elif args.mode in ['camera', 'dataset']:
        trainer = ASLSignTrainer()

        if args.mode == 'camera':
            # Collect data from camera
            print("\nAvailable signs to train:")
            alphabet_signs = [k for k in trainer.predefined_meanings.keys() if len(k) == 1 and k.isalpha()]
            common_signs = ['hello', 'thank_you', 'please', 'yes', 'no', 'sorry', 'i_love_you', 'you_are_welcome']

            print("Single letters:", ', '.join(alphabet_signs))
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
        else:  # args.mode == 'dataset'
            # Load image dataset from command line argument
            data_dir = args.data_path

            X, y = trainer.load_image_dataset(data_dir)

        if len(X) > 0:
            # Train the model
            accuracy = trainer.train_model(X, y)

            # Save the trained model
            os.makedirs("models", exist_ok=True)
            trainer.save_model("models/asl_sign_meaning_model.pkl")
            print("Training complete!")
        else:
            print("No data collected/trained - exiting.")
            return

    elif args.mode == 'load':
        # Load and test the model
        print("\nLoading model for testing...")
        trainer = ASLSignTrainer()

        # Use the model path from command line argument
        model_path = args.model_path

        try:
            trainer.load_model(model_path)
            print("Model loaded successfully. You can now use it with real_time_asl_meaning.py")
        except FileNotFoundError:
            print(f"Model file {model_path} not found.")
            return
    else:
        print("Invalid mode. Use --help for usage information.")
        return


if __name__ == "__main__":
    main()