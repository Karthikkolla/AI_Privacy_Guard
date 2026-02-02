"""
notification_system.py
Enhanced notification system
"""

import tkinter as tk
from tkinter import ttk
from typing import List, Dict, Callable, Optional
import threading


class AutoBlurNotification:
    def __init__(self, on_unblur_callback, on_dismiss_callback=None):
        self.on_unblur_callback = on_unblur_callback
        self.on_dismiss_callback = on_dismiss_callback
        self.window = None
        self.dismissed = False

    def show(self, detected_items, file_path, duration=10):
        # Run UI in main thread if possible, or isolated thread
        try:
            self.window = tk.Tk()
            self.window.title("🛡️ Privacy Guard")
            self.window.geometry("400x500")
            self.window.configure(bg='#1e1e1e')
            self.window.attributes('-topmost', True)

            # Header
            tk.Label(self.window, text="🔒 Content Auto-Blurred",
                     font=('Arial', 12, 'bold'), bg='#1e1e1e', fg='#4CAF50').pack(pady=10)

            # List Items
            for item in detected_items[:5]:
                tk.Label(self.window, text=f"• {item['entity_type']}: {item['content'][:20]}...",
                         bg='#1e1e1e', fg='white').pack(anchor='w', padx=20)

            # Buttons
            btn_frame = tk.Frame(self.window, bg='#1e1e1e')
            btn_frame.pack(pady=20)

            tk.Button(btn_frame, text="Unblur All", bg='#ff6b6b', fg='white',
                      command=lambda: self._unblur_all(detected_items, file_path)).pack(side=tk.LEFT, padx=5)

            tk.Button(btn_frame, text="Dismiss", bg='#4CAF50', fg='white',
                      command=self.window.destroy).pack(side=tk.LEFT, padx=5)

            # Auto close
            self.window.after(duration * 1000, lambda: self.window.destroy() if self.window else None)
            self.window.mainloop()

        except Exception as e:
            print(f"Notification Error: {e}")

    def _unblur_all(self, items, path):
        types = list(set(i['entity_type'] for i in items))
        self.on_unblur_callback(types, path)
        self.window.destroy()