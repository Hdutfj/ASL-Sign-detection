import re
import pyttsx3
from typing import List, Dict
import json


class TextConverter:
    """
    Converts ASL gesture tokens to natural English text and handles speech output
    """
    def __init__(self):
        self.tts_engine = pyttsx3.init()
        self.setup_tts()
        
        # Common ASL to English transformations
        self.contraction_map = {
            "good morning": "Good morning!",
            "how are you": "How are you?",
            "thank you": "Thank you.",
            "please": "Please.",
            "sorry": "Sorry.",
            "help": "Help!",
            "stop": "Stop.",
            "go": "Go.",
            "yes": "Yes.",
            "no": "No.",
            "hello": "Hello!",
            "bye": "Bye!",
        }
        
        # Grammar rules for natural English
        self.grammar_rules = [
            # Capitalize first letter of sentences
            (r'(^|\.\s+)([a-z])', lambda m: m.group(1) + m.group(2).upper()),
            # Add punctuation where appropriate
            (r'(\w+)\s*$', r'\1.'),
        ]
    
    def setup_tts(self):
        """
        Configure text-to-speech engine
        """
        self.tts_engine.setProperty('rate', 150)  # Speed of speech
        self.tts_engine.setProperty('volume', 0.9)  # Volume level (0.0-1.0)
        
        # Get available voices and set a preferred voice
        voices = self.tts_engine.getProperty('voices')
        if voices:
            # Choose the first available voice, typically female voice for clarity
            self.tts_engine.setProperty('voice', voices[1].id if len(voices) > 1 else voices[0].id)

    def convert_tokens_to_text(self, tokens: List[str]) -> str:
        """
        Convert a sequence of ASL gesture tokens to proper English text
        """
        # Join tokens with spaces
        raw_text = " ".join(tokens).strip()

        # First, try to identify sequences that form meaningful phrases
        # Convert to lowercase for comparison
        raw_lower = raw_text.lower()

        # Check for common phrases in the raw text sequence
        processed_text = raw_lower
        for phrase, replacement in self.contraction_map.items():
            # Replace whole phrases, not substrings
            processed_text = re.sub(r'\b' + re.escape(phrase) + r'\b', replacement, processed_text)

        # If the processed text contains abbreviations like "i l y" for "i love you",
        # convert those too
        abbreviation_patterns = {
            r'\bi\s+l\s+o\s+v\s+e\s+y\s+o\s+u\b': 'I love you.',
            r'\bt\s+h\s+a\s+n\s+k\s+y\s+o\s+u\b': 'Thank you.',
            r'\bh\s+e\s+l\s+l\s+o\b': 'Hello!',
            r'\bp\s+l\s+e\s+a\s+s\s+e\b': 'Please.',
            r'\bs\s+o\s+r\s+r\s+y\b': 'Sorry.',
        }
        for pattern, replacement in abbreviation_patterns.items():
            processed_text = re.sub(pattern, replacement, processed_text)

        # Apply remaining grammar rules
        for pattern, replacement in self.grammar_rules:
            processed_text = re.sub(pattern, replacement, processed_text)

        # Capitalize first letter if not already
        if processed_text and processed_text[0].islower():
            processed_text = processed_text[0].upper() + processed_text[1:]

        return processed_text

    def speak_text(self, text: str):
        """
        Convert text to speech and play it
        """
        if not text.strip():
            return
            
        print(f"Speaking: {text}")
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()

    def process_gesture_sequence(self, gesture_sequence: List[Dict]) -> str:
        """
        Process a sequence of gesture detections to produce natural text
        gesture_sequence: List of dicts with 'gesture', 'confidence', 'timestamp'
        """
        # Filter gestures by confidence threshold
        filtered_gestures = [
            g for g in gesture_sequence
            if g.get('confidence', 0) > 0.6  # Only high-confidence gestures
        ]

        # Extract gesture names
        tokens = [g['gesture'] for g in filtered_gestures]

        # Convert to text
        converted_text = self.convert_tokens_to_text(tokens)

        return converted_text

    def detect_phrase_from_sequence(self, gesture_sequence: List[Dict]) -> str:
        """
        Detect meaningful phrases from gesture sequence by looking for patterns
        """
        # Filter gestures by confidence threshold
        filtered_gestures = [
            g for g in gesture_sequence
            if g.get('confidence', 0) > 0.6  # Only high-confidence gestures
        ]

        # Extract gesture names as a sequence
        tokens = [g['gesture'] for g in filtered_gestures]

        # Look for known patterns in the sequence
        sequence_str = ' '.join(tokens).lower()

        # Check for known phrases
        phrase_patterns = {
            'i l o v e y o u': 'I love you.',
            't h a n k y o u': 'Thank you.',
            'h e l l o': 'Hello!',
            'p l e a s e': 'Please.',
            's o r r y': 'Sorry.',
        }

        for pattern, phrase in phrase_patterns.items():
            if pattern in sequence_str:
                return phrase

        # If no specific phrase detected, return the general conversion
        return self.convert_tokens_to_text(tokens)


class LanguageProcessor:
    """
    Advanced language processing for ASL to English conversion
    """
    def __init__(self):
        self.text_converter = TextConverter()

        # Vocabulary mapping for common ASL to English transformations
        self.vocabulary = {
            # Time expressions
            "morning": "Good morning",
            "afternoon": "Good afternoon",
            "evening": "Good evening",
            "night": "Good night",

            # Social expressions
            "please_repeat": "Could you please repeat that?",
            "do_not_understand": "I don't understand",

            # Basic needs
            "water": "I need water",
            "food": "I need food",
            "bathroom": "I need to use the bathroom",
            "medicine": "I need medicine",
        }

        # Sequences that form meaningful phrases
        self.sequence_patterns = {
            ('i', 'love', 'you'): "I love you.",
            ('t', 'h', 'a', 'n', 'k', 'you'): "Thank you.",
            ('h', 'e', 'l', 'l', 'o'): "Hello!",
            ('p', 'l', 'e', 'a', 's', 'e'): "Please.",
            ('s', 'o', 'r', 'r', 'y'): "Sorry.",
            ('h', 'o', 'w', 'are', 'you'): "How are you?",
        }
    
    def enhance_text_fluency(self, text: str) -> str:
        """
        Enhance the fluency and naturalness of the text
        """
        # Apply vocabulary transformations
        enhanced_text = text
        for asl_term, english_phrase in self.vocabulary.items():
            enhanced_text = enhanced_text.replace(asl_term, english_phrase)

        # Apply sequence pattern matching for phrases
        # Convert the text to individual tokens and check for patterns
        tokens = text.lower().replace('.', '').replace('!', '').replace('?', '').split()

        # Try to match sequences with known patterns
        for sequence, replacement in self.sequence_patterns.items():
            # Check if the token sequence appears in the text
            for i in range(len(tokens) - len(sequence) + 1):
                if tuple(tokens[i:i+len(sequence)]) == sequence:
                    # Replace the matching sequence with the phrase
                    enhanced_text = enhanced_text.replace(' '.join(sequence), replacement)
                    break  # Stop after the first match to avoid overlapping replacements

        # Fix common grammar issues
        enhanced_text = self.fix_common_errors(enhanced_text)

        return enhanced_text
    
    def fix_common_errors(self, text: str) -> str:
        """
        Fix common grammatical errors in converted text
        """
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Ensure proper punctuation
        if text and not text.endswith(('.', '!', '?')):
            text += '.'
        
        # Capitalize after punctuation
        text = re.sub(r'([.!?]\s+[a-z])', lambda m: m.group(0).upper(), text)
        
        return text


def main():
    """
    Example usage of the text converter
    """
    converter = TextConverter()
    lang_processor = LanguageProcessor()
    
    # Example gesture sequence
    example_sequence = [
        {'gesture': 'hello', 'confidence': 0.9, 'timestamp': 12345},
        {'gesture': 'how', 'confidence': 0.85, 'timestamp': 12346},
        {'gesture': 'are', 'confidence': 0.7, 'timestamp': 12347},
        {'gesture': 'you', 'confidence': 0.92, 'timestamp': 12348},
        {'gesture': 'today', 'confidence': 0.65, 'timestamp': 12349},
    ]
    
    # Convert the sequence
    raw_text = converter.process_gesture_sequence(example_sequence)
    enhanced_text = lang_processor.enhance_text_fluency(raw_text)
    
    print("Raw conversion:", raw_text)
    print("Enhanced text:", enhanced_text)
    
    # Speak the text
    converter.speak_text(enhanced_text)


if __name__ == "__main__":
    main()