"""
main_integrated.py
Complete Privacy Guard - Standalone Version
"""
import os
import sys
import logging
import warnings
import threading
from contextlib import contextmanager


# --- 🔇 THE HARDCORE SILENCER (Redirects OS-Level Errors) 🔇 ---
@contextmanager
def suppress_stderr_fd():
    """
    Redirects file descriptor 2 (stderr) to null.
    This silences C++ libraries like PaddlePaddle and TensorFlow.
    """
    try:
        # Open null device
        null_fd = os.open(os.devnull, os.O_RDWR)
        # Save the original stderr file descriptor
        save_fd = os.dup(sys.stderr.fileno())

        try:
            # Replace stderr with null
            os.dup2(null_fd, sys.stderr.fileno())
            yield
        finally:
            # Restore stderr
            os.dup2(save_fd, sys.stderr.fileno())
            os.close(null_fd)
            os.close(save_fd)
    except Exception:
        # If redirection fails (e.g. inside some IDEs), just run normally
        yield


# 1. Set environment variables
os.environ["PPOCR_SHOW_LOG"] = "False"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# 2. Silence Python Loggers
logging.getLogger("ppocr").setLevel(logging.CRITICAL)
logging.getLogger("paddle").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")
# -----------------------------------

import cv2
import numpy as np
import tkinter as tk
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Optional
import shutil

# Import our modules (Silencing imports too!)
# We use the new File Descriptor silencer here
with suppress_stderr_fd():
    from database_manager import DatabaseManager
    from detectors import SensitivityDetector
    from screenshot_interceptor import ScreenshotInterceptor
    from notification_system import AutoBlurNotification
    from settings_manager import SettingsWindow


class SecureMosaicBlur:
    """Irreversible Secure Mosaic Blur."""

    @staticmethod
    def apply_secure_blur(image: np.ndarray, bbox: List[int], pixelation_factor: int = 10) -> np.ndarray:
        x, y, w, h = bbox
        height, width = image.shape[:2]
        x, y = max(0, min(x, width - 1)), max(0, min(y, height - 1))
        w, h = max(1, min(w, width - x)), max(1, min(h, height - y))

        roi = image[y:y + h, x:x + w].copy()
        if roi.size == 0: return image

        small = cv2.resize(roi, (max(1, w // pixelation_factor), max(1, h // pixelation_factor)),
                           interpolation=cv2.INTER_LINEAR)
        mosaic = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        image[y:y + h, x:x + w] = cv2.GaussianBlur(mosaic, (max(3, w // 20) | 1, max(3, w // 20) | 1), 0)
        return image


class PrivacyGuardUI:
    """Interactive UI for user decisions."""

    def __init__(self):
        self.user_choice: Optional[str] = None

    def ask_user(self, entity_type: str, content: str, confidence: float, risk_level: str, threshold: int,
                 current_count: int) -> str:
        root = tk.Tk()
        root.title("🔒 Privacy Alert")
        root.geometry("500x350")
        root.configure(bg='#2b2b2b')

        tk.Label(root, text="⚠️ SENSITIVE DATA DETECTED", font=('Arial', 14, 'bold'), bg='#2b2b2b', fg='#ff6b6b').pack(
            pady=20)
        tk.Label(root, text=f"Type: {entity_type}\nRisk: {risk_level.upper()}", font=('Arial', 11), bg='#2b2b2b',
                 fg='white').pack()
        tk.Label(root, text=f"Content: {content[:40]}...", font=('Arial', 9), bg='#2b2b2b', fg='#cccccc').pack(pady=5)

        def on_blur(): self.user_choice = 'blur'; root.destroy()

        def on_allow(): self.user_choice = 'allow'; root.destroy()

        btn_frame = tk.Frame(root, bg='#2b2b2b')
        btn_frame.pack(pady=20)
        tk.Button(btn_frame, text="🔒 BLUR IT", command=on_blur, bg='#ff6b6b', fg='white', width=15).pack(side=tk.LEFT,
                                                                                                         padx=10)
        tk.Button(btn_frame, text="✓ ALLOW", command=on_allow, bg='#51cf66', fg='white', width=15).pack(side=tk.LEFT,
                                                                                                        padx=10)

        root.eval('tk::PlaceWindow . center')
        root.mainloop()
        return self.user_choice or 'blur'


class IntegratedPrivacyGuard:
    """Main Privacy Guard System."""

    def __init__(self, gallery_folder: str = "Gallery"):
        print("🛡️  INITIALIZING PRIVACY GUARD...")
        self.db = DatabaseManager()

        # Initialize detector SILENTLY
        print("🔧 Loading AI Engines (Please wait)...")
        # We wrap the initialization with the FD silencer to catch C++ logs
        with suppress_stderr_fd():
            self.detector = SensitivityDetector()
        print("✓ AI Engines Ready!")

        self.ui = PrivacyGuardUI()
        self.blur_engine = SecureMosaicBlur()
        self.staging_folder = Path(".temp_staging")
        self.gallery_folder = Path(gallery_folder)
        self.staging_folder.mkdir(exist_ok=True)
        self.gallery_folder.mkdir(exist_ok=True)
        self.recent_files: Dict[str, Dict] = {}

    def handle_screenshot(self, staging_path: Path):
        print(f"\n📸 PROCESSING: {staging_path.name}")
        try:
            image = cv2.imread(str(staging_path))
            if image is None: return

            original = image.copy()

            # Run Detections
            with ThreadPoolExecutor(max_workers=2) as executor:
                text_future = executor.submit(self.detector.detect_text_with_zones, str(staging_path))
                obj_future = executor.submit(self.detector.detect_objects, str(staging_path))
                detections = text_future.result() + obj_future.result()

            sensitive_items = self.detector.classify_sensitivity(detections)

            if not sensitive_items:
                final = self.gallery_folder / f"safe_{staging_path.name}"
                cv2.imwrite(str(final), image)
                staging_path.unlink()
                print(f"   ✅ Safe image saved.")
                return

            print(f"   🔒 Found {len(sensitive_items)} sensitive items.")
            blur_list = []

            for item in sensitive_items:
                pref = self.db.check_learned_preference(item['entity_type'])
                if pref['decision'] == 'auto_blur':
                    blur_list.append(item)
                elif pref['decision'] == 'ask':
                    choice = self.ui.ask_user(item['entity_type'], item['content'], item['confidence'],
                                              pref['risk_level'], pref['threshold'], pref['blur_count'])
                    self.db.save_user_decision(item['entity_type'], choice, item['content'], item['confidence'])
                    if choice == 'blur': blur_list.append(item)

            # Apply Blur
            if blur_list:
                print(f"   🎨 Blurring {len(blur_list)} items...")
                for item in blur_list:
                    image = self.blur_engine.apply_secure_blur(image, item['bbox'])

                final_path = self.gallery_folder / f"protected_{staging_path.name}"
                cv2.imwrite(str(final_path), image)
                self.recent_files[str(final_path)] = {'original': original, 'detections': sensitive_items,
                                                      'blurred_items': blur_list}
                staging_path.unlink()
                print(f"   ✅ Protected & Saved.")

                # Notification
                threading.Thread(
                    target=lambda: AutoBlurNotification(self._selective_unblur, lambda: None).show(blur_list,
                                                                                                   str(final_path)),
                    daemon=True).start()
            else:
                final_path = self.gallery_folder / f"safe_{staging_path.name}"
                cv2.imwrite(str(final_path), image)
                staging_path.unlink()
                print("   ✅ Allowed & Saved.")

        except Exception as e:
            print(f"❌ Error: {e}")

    def _selective_unblur(self, types, path):
        if path not in self.recent_files: return
        data = self.recent_files[path]
        img = data['original'].copy()

        # Re-blur everything EXCEPT the requested types
        to_blur = [i for i in data['blurred_items'] if i['entity_type'] not in types]
        for item in to_blur:
            img = self.blur_engine.apply_secure_blur(img, item['bbox'])

        new_path = self.gallery_folder / f"unblurred_{Path(path).name}"
        cv2.imwrite(str(new_path), img)
        print(f"\n🔓 Unblurred content saved to: {new_path.name}")

    def start(self):
        print("\n" + "=" * 50)

        def on_capture(path):
            print(f"\n🚨 INTERCEPTED: {path.name}")
            self.handle_screenshot(path)

        interceptor = ScreenshotInterceptor(on_capture, str(self.staging_folder))
        print(f"🎯 Monitoring: {interceptor.screenshot_paths}")
        print("✅ SYSTEM ACTIVE.")

        threading.Thread(target=interceptor.start_monitoring, daemon=True).start()

        try:
            while True:
                cmd = input("\n> ").strip().lower()
                if cmd == 'q':
                    break
                elif cmd == 'stats':
                    s = self.db.get_statistics()
                    print(f"Decisions: {s['total_decisions']} | Undos: {s['total_undos']}")
        except KeyboardInterrupt:
            pass


def main():
    IntegratedPrivacyGuard().start()


if __name__ == "__main__":
    main()