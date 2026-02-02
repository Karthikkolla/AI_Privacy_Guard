"""
screenshot_interceptor.py
OS-Level Screenshot Interceptor for Windows/macOS/Linux
"""

import os
import time
import shutil
from pathlib import Path
from typing import Callable, Optional
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent
import platform


class ScreenshotInterceptor(FileSystemEventHandler):
    """Intercepts screenshots at OS level before they hit cloud storage."""

    def __init__(self, callback: Callable[[Path], None], staging_folder: str = ".temp_staging"):
        self.callback = callback
        self.staging_folder = Path(staging_folder)
        self.staging_folder.mkdir(exist_ok=True)
        self.screenshot_paths = self._get_screenshot_locations()
        self.processed_files = set()
        self.valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp'}

        print(f"🎯 Interceptor Active on: {[str(p) for p in self.screenshot_paths]}")

    def _get_screenshot_locations(self) -> list[Path]:
        """Get platform-specific screenshot save locations."""
        system = platform.system()
        locations = []
        user_profile = Path.home()

        if system == "Windows":
            paths = [
                user_profile / "OneDrive" / "Screenshots",
                user_profile / "Pictures" / "Screenshots",
                user_profile / "Desktop"
            ]
        elif system == "Darwin":  # macOS
            paths = [user_profile / "Desktop"]
        else:  # Linux
            paths = [user_profile / "Pictures" / "Screenshots"]

        for p in paths:
            if p.exists():
                locations.append(p)

        if not locations:
            fallback = Path("Screenshots")
            fallback.mkdir(exist_ok=True)
            locations.append(fallback)

        return locations

    def on_created(self, event: FileCreatedEvent) -> None:
        if event.is_directory: return
        file_path = Path(event.src_path)

        if file_path.suffix.lower() not in self.valid_extensions: return
        if str(file_path) in self.processed_files: return
        if not self._is_likely_screenshot(file_path): return

        print(f"\n🚨 SCREENSHOT INTERCEPTED: {file_path.name}")
        self.processed_files.add(str(file_path))

        # CRITICAL: Wait for file write to complete
        time.sleep(1.0)

        try:
            staging_path = self._move_to_staging(file_path)
            if staging_path:
                self.callback(staging_path)
        except Exception as e:
            print(f"❌ Error intercepting: {e}")

    def _is_likely_screenshot(self, file_path: Path) -> bool:
        name = file_path.name.lower()
        indicators = ['screenshot', 'screen shot', 'capture', 'shot_', 'img_', 'picture']
        return any(i in name for i in indicators) or file_path.stat().st_size > 10000

    def _move_to_staging(self, file_path: Path) -> Optional[Path]:
        try:
            staging_path = self.staging_folder / file_path.name
            shutil.move(str(file_path), str(staging_path))
            print(f"   ✓ Cloud sync BLOCKED -> Moved to staging")
            return staging_path
        except Exception as e:
            print(f"   ❌ Move failed: {e}")
            return None

    def start_monitoring(self) -> None:
        observers = []
        for path in self.screenshot_paths:
            observer = Observer()
            observer.schedule(self, str(path), recursive=False)
            observer.start()
            observers.append(observer)

        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            for o in observers: o.stop()