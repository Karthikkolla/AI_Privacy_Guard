"""
main_integrated.py
Complete Privacy Guard - Standalone Version
All components included, no external dependencies on main_privacy_guard.py
"""

import os
import sys
import logging
import warnings

# --- 🚨 CRITICAL FIX: Silence Warnings BEFORE importing other modules ---
# 1. Setup environment variables to suppress PaddleOCR logs
os.environ['PPOCR_SHOW_LOG'] = 'False'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# 2. Force-silence specific loggers (Privacy Engine & OCR)
logging.getLogger('ppocr').setLevel(logging.ERROR)
logging.getLogger('paddle').setLevel(logging.ERROR)
logging.getLogger("presidio_analyzer").setLevel(logging.ERROR)
logging.getLogger("presidio_analyzer.recognizer_registry.recognizers_loader_utils").setLevel(logging.ERROR)

# 3. Filter generic Python warnings
warnings.filterwarnings('ignore')
# ----------------------------------------------------------------------

import cv2
import numpy as np
import tkinter as tk
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Optional, Callable
import threading
import shutil

# Import our modules (Now safe to import without triggering logs)
from database_manager import DatabaseManager
from detectors import SensitivityDetector
from screenshot_interceptor import ScreenshotInterceptor
from notification_system import AutoBlurNotification
from settings_manager import SettingsWindow


class SecureMosaicBlur:
    """Irreversible Secure Mosaic Blur - prevents AI deblurring attacks."""

    @staticmethod
    def apply_secure_blur(image: np.ndarray, bbox: List[int],
                          pixelation_factor: int = 10) -> np.ndarray:
        """Apply secure mosaic blur that is resistant to AI deblurring."""
        x, y, w, h = bbox

        # Ensure bounds are within image dimensions
        height, width = image.shape[:2]
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        w = max(1, min(w, width - x))
        h = max(1, min(h, height - y))

        # Extract region of interest
        roi = image[y:y + h, x:x + w].copy()

        if roi.size == 0:
            return image

        # Pixelate - Downscale to create large blocks
        small_size = (max(1, w // pixelation_factor),
                      max(1, h // pixelation_factor))

        pixelated = cv2.resize(roi, small_size, interpolation=cv2.INTER_LINEAR)

        # Upscale back using NEAREST neighbor (preserves pixel blocks)
        mosaic = cv2.resize(pixelated, (w, h), interpolation=cv2.INTER_NEAREST)

        # Apply light Gaussian blur to soften edges
        kernel_size = max(3, min(15, w // 20))
        if kernel_size % 2 == 0:
            kernel_size += 1

        softened = cv2.GaussianBlur(mosaic, (kernel_size, kernel_size), 0)

        # Replace region in original image
        image[y:y + h, x:x + w] = softened

        return image


class PrivacyGuardUI:
    """Interactive UI for user decisions with risk level display."""

    def __init__(self):
        self.user_choice: Optional[str] = None

    def ask_user(self, entity_type: str, content: str, confidence: float,
                 risk_level: str, threshold: int, current_count: int) -> str:
        """Enhanced user prompt with risk information and learning progress."""
        root = tk.Tk()
        root.title("🔒 Privacy Guard Alert")
        root.geometry("500x350")
        root.configure(bg='#2b2b2b')

        # Risk-based color coding
        risk_colors = {
            'low': '#51cf66',
            'medium': '#ffd700',
            'high': '#ff6b6b',
            'critical': '#ff0000'
        }
        risk_color = risk_colors.get(risk_level, '#ffd700')

        # Warning message
        warning_frame = tk.Frame(root, bg='#2b2b2b')
        warning_frame.pack(pady=20)

        tk.Label(
            warning_frame,
            text="⚠️ SENSITIVE DATA DETECTED",
            font=('Arial', 14, 'bold'),
            bg='#2b2b2b',
            fg='#ff6b6b'
        ).pack()

        # Details frame
        details_frame = tk.Frame(root, bg='#2b2b2b')
        details_frame.pack(pady=10)

        tk.Label(
            details_frame,
            text=f"Type: {entity_type}",
            font=('Arial', 11, 'bold'),
            bg='#2b2b2b',
            fg='white'
        ).pack()

        tk.Label(
            details_frame,
            text=f"Risk Level: {risk_level.upper()}",
            font=('Arial', 10),
            bg='#2b2b2b',
            fg=risk_color
        ).pack()

        tk.Label(
            details_frame,
            text=f"Content: {content[:50]}...",
            font=('Arial', 9),
            bg='#2b2b2b',
            fg='#cccccc'
        ).pack()

        tk.Label(
            details_frame,
            text=f"Confidence: {confidence:.1%}",
            font=('Arial', 9),
            bg='#2b2b2b',
            fg='#cccccc'
        ).pack()

        # Learning progress indicator
        tk.Label(
            details_frame,
            text=f"Learning Progress: {current_count}/{threshold} decisions needed",
            font=('Arial', 8),
            bg='#2b2b2b',
            fg='#888888'
        ).pack(pady=5)

        # Question
        tk.Label(
            root,
            text="What should I do with this data?",
            font=('Arial', 10),
            bg='#2b2b2b',
            fg='white'
        ).pack(pady=10)

        # Button frame
        button_frame = tk.Frame(root, bg='#2b2b2b')
        button_frame.pack(pady=10)

        def on_blur() -> None:
            self.user_choice = 'blur'
            root.destroy()

        def on_allow() -> None:
            self.user_choice = 'allow'
            root.destroy()

        tk.Button(
            button_frame,
            text="🔒 BLUR IT (Safe)",
            command=on_blur,
            bg='#ff6b6b',
            fg='white',
            font=('Arial', 11, 'bold'),
            width=18,
            height=2
        ).pack(side=tk.LEFT, padx=10)

        tk.Button(
            button_frame,
            text="✓ ALLOW (I Trust This)",
            command=on_allow,
            bg='#51cf66',
            fg='white',
            font=('Arial', 11, 'bold'),
            width=18,
            height=2
        ).pack(side=tk.LEFT, padx=10)

        # Center window on screen
        root.update_idletasks()
        x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
        y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
        root.geometry(f"+{x}+{y}")

        root.mainloop()

        return self.user_choice or 'blur'


class IntegratedPrivacyGuard:
    """Complete integrated privacy guard with OS-level interception."""

    def __init__(self, gallery_folder: str = "Gallery"):
        """Initialize the integrated privacy guard system."""
        print("🛡️  INITIALIZING INTEGRATED PRIVACY GUARD...")

        # Core components
        self.db = DatabaseManager()

        # Initialize detector
        # Note: We removed the duplicate 'Initializing' print statement here
        # because SensitivityDetector prints its own message.
        self.detector = SensitivityDetector()
        print("✓ Detection engines ready with security enhancements!")

        self.ui = PrivacyGuardUI()
        self.blur_engine = SecureMosaicBlur()

        # Folders
        self.staging_folder = Path(".temp_staging")
        self.gallery_folder = Path(gallery_folder)

        self.staging_folder.mkdir(exist_ok=True)
        self.gallery_folder.mkdir(exist_ok=True)

        # Track recently processed files for unblur feature
        self.recent_files: Dict[str, Dict] = {}

    def handle_screenshot(self, staging_path: Path) -> None:
        """Main processing pipeline for intercepted screenshot."""
        print(f"\n📸 PROCESSING: {staging_path.name}")
        print("   🔍 Scanning for sensitive data...")

        try:
            # Load image
            image = cv2.imread(str(staging_path))
            if image is None:
                print(f"   ❌ Cannot read image")
                return

            # Save original for potential unblur
            original_image = image.copy()

            # Step 1: Parallel Detection
            with ThreadPoolExecutor(max_workers=2) as executor:
                text_future = executor.submit(
                    self.detector.detect_text_with_zones,
                    str(staging_path)
                )
                object_future = executor.submit(
                    self.detector.detect_objects,
                    str(staging_path)
                )

                text_detections = text_future.result()
                object_detections = object_future.result()

            all_detections = text_detections + object_detections

            # Step 2: Entity Recognition
            sensitive_items = self.detector.classify_sensitivity(all_detections)

            if not sensitive_items:
                print("   ✅ Safe image.")
                final_path = self.gallery_folder / f"safe_{staging_path.name}"
                cv2.imwrite(str(final_path), image)
                staging_path.unlink()
                print(f"   💾 Saved to: {final_path.relative_to(Path.cwd())}")
                return

            print(f"   🔒 Detected {len(sensitive_items)} sensitive item(s)")

            # Step 3: Process each sensitive item
            blur_decisions: List[Dict] = []
            auto_blurred_items: List[Dict] = []
            items_needing_user_input: List[Dict] = []

            for item in sensitive_items:
                entity_type = item['entity_type']
                print(f"      • {entity_type}: {item['content'][:30]}...")

                # Check learned preference
                preference = self.db.check_learned_preference(entity_type)

                if preference['decision'] == 'auto_blur':
                    blur_decisions.append(item)
                    auto_blurred_items.append(item)
                    print(f"        → Auto-blurring (learned)")

                elif preference['decision'] == 'auto_allow':
                    print(f"        → Auto-allowing (learned)")
                    self.db.save_user_decision(
                        entity_type=entity_type,
                        action='allow',
                        entity_content=item['content'],
                        confidence=item['confidence']
                    )

                else:
                    items_needing_user_input.append(item)

            # Step 4: Ask user for items that need input
            if items_needing_user_input:
                print(f"   ❓ Need your decision for {len(items_needing_user_input)} item(s)")

                for item in items_needing_user_input:
                    entity_type = item['entity_type']
                    preference = self.db.check_learned_preference(entity_type)

                    decision = self.ui.ask_user(
                        entity_type=entity_type,
                        content=item['content'],
                        confidence=item['confidence'],
                        risk_level=preference['risk_level'],
                        threshold=preference['threshold'],
                        current_count=max(
                            preference['blur_count'],
                            preference['allow_count']
                        )
                    )

                    self.db.save_user_decision(
                        entity_type=entity_type,
                        action=decision,
                        entity_content=item['content'],
                        confidence=item['confidence']
                    )

                    if decision == 'blur':
                        blur_decisions.append(item)

            # Step 5: Apply blur if needed
            if blur_decisions:
                print(f"   🎨 Applying blur to {len(blur_decisions)} region(s)...")
                for item in blur_decisions:
                    image = self.blur_engine.apply_secure_blur(image, item['bbox'])

                final_path = self.gallery_folder / f"protected_{staging_path.name}"
                cv2.imwrite(str(final_path), image)

                # Store info for potential unblur
                self.recent_files[str(final_path)] = {
                    'original': original_image,
                    'detections': sensitive_items,
                    'blurred_items': blur_decisions,
                    'staging_path': staging_path
                }

                staging_path.unlink()

                print(f"   ✅ Protected & saved to: {final_path.relative_to(Path.cwd())}")

                # Show notification if auto-blurred
                if auto_blurred_items:
                    self._show_auto_blur_notification(
                        auto_blurred_items,
                        str(final_path)
                    )

            else:
                # All items allowed - save without blur
                final_path = self.gallery_folder / f"safe_{staging_path.name}"
                cv2.imwrite(str(final_path), image)
                staging_path.unlink()

                print(f"   ✅ Saved to: {final_path.relative_to(Path.cwd())}")

        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            traceback.print_exc()

    def _show_auto_blur_notification(self, blurred_items: List[Dict], file_path: str):
        """Show notification for auto-blurred content in separate thread."""

        def show_notification():
            def on_unblur(entity_types: List[str], path: str):
                self._handle_selective_unblur(entity_types, path)

            def on_dismiss():
                pass

            notification = AutoBlurNotification(on_unblur, on_dismiss)
            notification.show(blurred_items, file_path, duration=10)

        thread = threading.Thread(target=show_notification, daemon=True)
        thread.start()

    def _handle_selective_unblur(self, entity_types: List[str], file_path: str):
        """Handle selective unblurring of specific entity types."""
        print(f"\n🔓 Unblurring {len(entity_types)} type(s)...")

        if file_path not in self.recent_files:
            print("   ❌ Cannot unblur: original data not found")
            return

        file_info = self.recent_files[file_path]
        original = file_info['original']
        blurred_items = file_info['blurred_items']

        # Create new image starting from original
        result_image = original.copy()

        # Re-blur only items NOT in the unblur list
        items_to_keep_blurred = [
            item for item in blurred_items
            if item['entity_type'] not in entity_types
        ]

        for item in items_to_keep_blurred:
            result_image = self.blur_engine.apply_secure_blur(
                result_image,
                item['bbox']
            )

        # Save the selectively unblurred version
        path_obj = Path(file_path)
        new_name = f"partial_unblur_{path_obj.name}"
        new_path = self.gallery_folder / new_name

        cv2.imwrite(str(new_path), result_image)

        # Delete the fully blurred version
        if path_obj.exists():
            path_obj.unlink()

        print(f"   ✅ Saved: {new_path.relative_to(Path.cwd())}")

        # Reset preferences for unblurred types
        for entity_type in entity_types:
            self.db.reset_preference(
                entity_type,
                reason=f"User unblurred from notification"
            )

    def show_settings(self):
        """Show settings window."""

        def on_settings_changed():
            print("⚙️ Settings updated")

        settings = SettingsWindow(self.db, on_settings_changed)
        settings.show()

    def start(self):
        """Start the privacy guard system."""
        print("\n" + "=" * 70)

        # Create OS interceptor
        def on_screenshot_detected(staging_path: Path):
            print(f"\n🚨 SCREENSHOT INTERCEPTED: {staging_path.name}")
            print("   ✓ Cloud sync BLOCKED -> Moved to staging")
            self.handle_screenshot(staging_path)

        interceptor = ScreenshotInterceptor(
            callback=on_screenshot_detected,
            staging_folder=str(self.staging_folder)
        )

        print(f"🎯 Interceptor Active on: {[str(p) for p in interceptor.screenshot_paths]}")
        print("\n✅ SYSTEM RUNNING. Take a screenshot to test!")
        print("   (Commands: s=settings, q=quit, stats=statistics)")

        # Start interceptor in separate thread
        interceptor_thread = threading.Thread(
            target=interceptor.start_monitoring,
            daemon=True
        )
        interceptor_thread.start()

        # Simple command loop
        try:
            while True:
                cmd = input("\n> ").strip().lower()

                if cmd == 's':
                    self.show_settings()
                elif cmd == 'q':
                    print("Exiting...")
                    break
                elif cmd == 'stats':
                    self._show_statistics()
                elif cmd == 'help':
                    print("\nCommands:")
                    print("  s      - Open settings")
                    print("  stats - Show statistics")
                    print("  q      - Quit")
                elif cmd:
                    print(f"Unknown command: {cmd}")

        except KeyboardInterrupt:
            print("\n\n⏹️ Stopped")

        self._show_statistics()

    def _show_statistics(self):
        """Display system statistics."""
        stats = self.db.get_statistics()

        print("\n" + "=" * 70)
        print("📊 STATISTICS")
        print("=" * 70)
        print(f"Total decisions: {stats['total_decisions']}")
        print(f"Total undos: {stats['total_undos']}")

        if stats['details']:
            print("\nBreakdown:")
            for entity_type, risk_level, action, count in stats['details']:
                print(f"  [{risk_level:8}] {entity_type:15} → {action:6} : {count:3}x")

        print("=" * 70)


def main():
    """Main entry point."""

    # Check dependencies
    try:
        import cv2
        import numpy
        from paddleocr import PaddleOCR
        from ultralytics import YOLO
        from watchdog.observers import Observer
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("\n📦 Please install:")
        print("pip install opencv-python numpy paddleocr ultralytics watchdog")
        sys.exit(1)

    # Initialize and start
    guard = IntegratedPrivacyGuard(gallery_folder="Gallery")
    guard.start()


if __name__ == "__main__":
    main()