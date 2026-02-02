"""
detectors.py
Production-Grade Detection System with Security Trap Fixes
Fixed: PaddleOCR show_log parameter (ValueError fix), Presidio optional import, Red Warning Silence
"""

import re
import cv2
import numpy as np
from typing import List, Dict, Tuple
from paddleocr import PaddleOCR
from ultralytics import YOLO

# Try to import presidio, use fallback if not available
try:
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    PRESIDIO_AVAILABLE = True
except ImportError:
    print("⚠️ Presidio not available - using basic pattern matching")
    PRESIDIO_AVAILABLE = False
    AnalyzerEngine = None
    Pattern = None
    PatternRecognizer = None


class SensitivityDetector:
    """
    Advanced detection system with dark mode handling, notification zone scanning,
    and fuzzy pattern matching for credit cards.
    """

    def __init__(self, yolo_model: str = 'yolov8n.pt'):
        """Initialize all detection engines."""
        print("🔧 Initializing Security-Enhanced Detection Engines...")

        # --- FIX: Silence the Privacy Engine Logs ---
        import logging
        logging.getLogger("presidio_analyzer").setLevel(logging.ERROR)
        logging.getLogger("presidio_analyzer.recognizer_registry.recognizers_loader_utils").setLevel(logging.ERROR)
        # --------------------------------------------

        # Text Detection: PaddleOCR (Fixed to catch ValueError too)
        try:
            # Try initializing with log suppression
            self.ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        except (TypeError, ValueError):
            # Fallback if show_log is not supported by this version
            print("  Note: Using PaddleOCR without show_log parameter")
            self.ocr = PaddleOCR(use_angle_cls=True, lang='en')

        # Visual Detection: YOLOv8
        self.yolo = YOLO(yolo_model)

        # Entity Recognition: Presidio (optional)
        if PRESIDIO_AVAILABLE:
            self.analyzer = AnalyzerEngine()
            self._setup_custom_recognizers()
        else:
            self.analyzer = None
            print("  Using basic regex patterns instead of Presidio")

        # Map YOLO classes to sensitive types
        self.sensitive_object_mapping = {
            'person': 'PERSON',
            'credit_card': 'CREDIT_CARD',
            'id_card': 'ID_CARD',
            'passport': 'PASSPORT'
        }

        print("✓ Detection engines ready with security enhancements!")

    def _setup_custom_recognizers(self):
        """Add custom patterns for OTP, credit cards, and passwords."""
        if not PRESIDIO_AVAILABLE:
            return

        # OTP Pattern (4-8 digit codes)
        otp_pattern = Pattern(
            name="otp_pattern",
            regex=r'\b\d{4,8}\b',
            score=0.6
        )

        otp_recognizer = PatternRecognizer(
            supported_entity="OTP",
            patterns=[otp_pattern]
        )

        # Password Pattern
        password_pattern = Pattern(
            name="password_pattern",
            regex=r'(?i)(password|passwd|pwd)[\s:=]+[\S]+',
            score=0.7
        )

        password_recognizer = PatternRecognizer(
            supported_entity="PASSWORD",
            patterns=[password_pattern]
        )

        self.analyzer.registry.add_recognizer(otp_recognizer)
        self.analyzer.registry.add_recognizer(password_recognizer)

    def check_dark_mode(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        *** FIX TRAP #4: Dark Mode Detection ***
        Checks if image has dark background that needs inversion for OCR.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        is_dark = mean_brightness < 127

        if is_dark:
            print(f"🌙 DARK MODE DETECTED: Brightness={mean_brightness:.1f}/255")

        return is_dark, float(mean_brightness)

    def create_ocr_optimized_image(self, image_path: str) -> Tuple[str, bool]:
        """
        *** FIX TRAP #4: Pre-process image for OCR ***
        Creates an inverted copy if dark mode is detected.
        """
        image = cv2.imread(image_path)
        is_dark, brightness = self.check_dark_mode(image)

        if is_dark:
            # Invert colors for better OCR
            inverted = cv2.bitwise_not(image)

            # Save temporary inverted image
            temp_path = image_path.replace('.png', '_inverted_temp.png')
            cv2.imwrite(temp_path, inverted)

            print(f"✓ Created inverted copy for OCR: {temp_path}")
            return temp_path, True

        return image_path, False

    def detect_text_with_zones(self, image_path: str) -> List[Dict]:
        """
        *** FIX TRAP #5: Notification Zone Enhanced Detection ***
        Scans the entire image with special attention to notification area.
        """
        results = []

        # Get OCR-optimized image
        ocr_image_path, was_inverted = self.create_ocr_optimized_image(image_path)

        try:
            # Load image to get dimensions
            image = cv2.imread(image_path)
            height, width = image.shape[:2]

            # Define notification zone (top 15% of screen)
            notification_zone_height = int(height * 0.15)

            # Run OCR on entire image
            ocr_results = self.ocr.ocr(ocr_image_path)

            if ocr_results and ocr_results[0]:
                for line in ocr_results[0]:
                    # Handle different PaddleOCR response formats
                    try:
                        # Try new format: [[bbox, (text, confidence)]]
                        bbox, (text, confidence) = line
                    except (ValueError, TypeError):
                        # Try alternative format: [bbox, text, confidence]
                        try:
                            bbox = line[0]
                            text = line[1][0]
                            confidence = line[1][1]
                        except:
                            print(f"⚠️ Unexpected OCR result format: {line}")
                            continue

                    # Convert polygon to [x, y, w, h]
                    x_coords = [p[0] for p in bbox]
                    y_coords = [p[1] for p in bbox]
                    x, y = int(min(x_coords)), int(min(y_coords))
                    w = int(max(x_coords) - x)
                    h = int(max(y_coords) - y)

                    # Check if in notification zone
                    in_notification_zone = y < notification_zone_height

                    # Boost confidence for notification zone detections
                    adjusted_confidence = confidence
                    if in_notification_zone:
                        adjusted_confidence = min(confidence * 1.15, 1.0)

                    results.append({
                        'type': 'text',
                        'content': text,
                        'bbox': [x, y, w, h],
                        'confidence': float(adjusted_confidence),
                        'original_confidence': float(confidence),
                        'zone': 'notification' if in_notification_zone else 'main',
                        'was_inverted': was_inverted
                    })

            # Clean up temporary inverted image
            if was_inverted:
                import os
                try:
                    os.remove(ocr_image_path)
                except:
                    pass

        except Exception as e:
            print(f"⚠️ OCR Error: {e}")
            import traceback
            traceback.print_exc()

        return results

    def fuzzy_credit_card_detection(self, text: str) -> Dict[str, any]:
        """
        *** FIX TRAP #6: Fuzzy Pattern Matching for Credit Cards ***
        Instead of looking for perfect 16-digit numbers, this looks for
        groups of 4 digits that appear near credit card keywords.
        """
        text_lower = text.lower()

        # Credit card indicator keywords
        cc_keywords = [
            'card', 'visa', 'mastercard', 'amex', 'discover',
            'exp', 'cvv', 'cvc', 'valid', 'debit', 'credit'
        ]

        # Check for keyword presence
        has_keyword = any(keyword in text_lower for keyword in cc_keywords)

        # Find groups of 4 digits
        digit_groups = re.findall(r'\b\d{4}\b', text)

        # Find sequences of 13-19 digits
        long_numbers = re.findall(r'\b\d[\d\s\-]{11,17}\d\b', text)

        # Calculate confidence score
        confidence = 0.0
        reasons = []

        if has_keyword:
            confidence += 0.4
            reasons.append("CC keyword found")

        if len(digit_groups) >= 3:
            confidence += 0.3
            reasons.append(f"{len(digit_groups)} digit groups")

        if long_numbers:
            confidence += 0.3
            reasons.append("Long number sequence")

        is_likely_cc = confidence >= 0.6

        if is_likely_cc:
            print(f"💳 FUZZY CC MATCH: confidence={confidence:.2f}, reasons={reasons}")

        return {
            'is_credit_card': is_likely_cc,
            'confidence': confidence,
            'reasons': reasons,
            'digit_groups_found': len(digit_groups),
            'has_cc_keyword': has_keyword
        }

    def detect_objects(self, image_path: str) -> List[Dict]:
        """Visual object detection using YOLOv8."""
        results = []

        try:
            detections = self.yolo(image_path, verbose=False)

            for detection in detections:
                boxes = detection.boxes

                for i in range(len(boxes)):
                    class_id = int(boxes.cls[i])
                    class_name = detection.names[class_id]

                    if class_name in self.sensitive_object_mapping:
                        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                        x, y = int(x1), int(y1)
                        w, h = int(x2 - x1), int(y2 - y1)

                        results.append({
                            'type': 'object',
                            'content': class_name,
                            'bbox': [x, y, w, h],
                            'confidence': float(boxes.conf[i]),
                            'zone': 'main'
                        })

        except Exception as e:
            print(f"⚠️ YOLO Error: {e}")

        return results

    def recognize_entities(self, text: str) -> List[str]:
        """Enhanced entity recognition with fuzzy credit card detection."""
        entities = []

        # Check for fuzzy credit card patterns FIRST
        cc_result = self.fuzzy_credit_card_detection(text)
        if cc_result['is_credit_card']:
            entities.append('CREDIT_CARD')

        # Use Presidio if available, otherwise use regex
        if self.analyzer and PRESIDIO_AVAILABLE:
            presidio_results = self.analyzer.analyze(
                text=text,
                language='en',
                entities=['EMAIL_ADDRESS', 'PHONE_NUMBER', 'OTP', 'PASSWORD']
            )

            for result in presidio_results:
                entity_type = result.entity_type

                if entity_type == 'EMAIL_ADDRESS':
                    entities.append('EMAIL')
                elif entity_type == 'PHONE_NUMBER':
                    entities.append('PHONE')
                elif entity_type == 'OTP':
                    entities.append('OTP')
                elif entity_type == 'PASSWORD':
                    entities.append('PASSWORD')
        else:
            # Fallback: Basic regex patterns
            # Email detection
            if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text):
                entities.append('EMAIL')

            # Phone detection
            if re.search(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', text):
                entities.append('PHONE')

            # OTP detection
            if re.search(r'\b\d{4,8}\b', text):
                entities.append('OTP')

            # Password detection
            if re.search(r'(?i)(password|passwd|pwd)[\s:=]+[\S]+', text):
                entities.append('PASSWORD')

        return list(set(entities))

    def classify_sensitivity(self, detections: List[Dict]) -> List[Dict]:
        """Classify all detections with enhanced entity recognition."""
        enhanced = []

        for det in detections:
            if det['type'] == 'text':
                entities = self.recognize_entities(det['content'])

                if entities:
                    det['entity_type'] = entities[0]
                    det['is_sensitive'] = True
                    det['all_entities'] = entities
                    enhanced.append(det)

            elif det['type'] == 'object':
                class_name = det['content']
                if class_name in self.sensitive_object_mapping:
                    det['entity_type'] = self.sensitive_object_mapping[class_name]
                    det['is_sensitive'] = True
                    enhanced.append(det)

        return enhanced