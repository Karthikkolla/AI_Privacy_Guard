"""
settings_manager.py
User preferences management
"""
import tkinter as tk
from tkinter import messagebox
from database_manager import DatabaseManager


class SettingsWindow:
    def __init__(self, db: DatabaseManager, on_change=None):
        self.db = db
        self.on_change = on_change
        self.window = None

    def show(self):
        self.window = tk.Tk()
        self.window.title("⚙️ Privacy Settings")
        self.window.geometry("500x600")
        self.window.configure(bg='#1e1e1e')

        tk.Label(self.window, text="Learning Statistics", font=('Arial', 14, 'bold'),
                 bg='#1e1e1e', fg='white').pack(pady=20)

        stats = self.db.get_statistics()
        tk.Label(self.window, text=f"Total Decisions: {stats['total_decisions']}",
                 bg='#1e1e1e', fg='#cccccc').pack()

        tk.Button(self.window, text="⚠️ RESET ALL MEMORY", bg='#f44336', fg='white',
                  command=self._reset_all).pack(pady=40)

        self.window.mainloop()

    def _reset_all(self):
        if messagebox.askyesno("Reset", "Clear all learning data?"):
            types = ['OTP', 'EMAIL', 'PHONE', 'CREDIT_CARD', 'PASSWORD', 'SSN', 'PERSON']
            for t in types: self.db.reset_preference(t)
            messagebox.showinfo("Done", "System memory wiped.")
            if self.on_change: self.on_change()
            self.window.destroy()