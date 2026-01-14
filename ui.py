import os
import tkinter as tk
from tkinter import filedialog, ttk

import main as detector

BG = "#0f172a"
FG = "#e5e7eb"
SUB_FG = "#9ca3af"
ACCENT = "#10b981"
BASE_FONT = ("Segoe UI", 10)
TITLE_FONT = ("Segoe UI Semibold", 14)
SUB_FONT = ("Segoe UI", 10)

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Potato vs Stone Classifier")
        self.geometry("560x240")
        self.resizable(False, False)
        self.configure(bg=BG)

        self.style = ttk.Style(self)
        self.style.theme_use("clam")
        self.style.configure("TFrame", background=BG)
        self.style.configure("Card.TFrame", background=BG)
        self.style.configure("TLabel", background=BG, foreground=FG, font=BASE_FONT)
        self.style.configure("Title.TLabel", background=BG, foreground=ACCENT, font=TITLE_FONT)
        self.style.configure("Sub.TLabel", background=BG, foreground=SUB_FG, font=SUB_FONT)
        self.style.configure("TButton", font=BASE_FONT, padding=6)
        self.style.configure("Run.TButton", font=("Segoe UI Semibold", 10), padding=8, foreground=BG, background=ACCENT)
        self.style.map("Run.TButton", background=[("active", "#34d399")])
        self.style.configure("TCheckbutton", background=BG, foreground=FG, font=BASE_FONT)

        content = ttk.Frame(self, padding=(14, 14, 14, 14), style="Card.TFrame")
        content.grid(row=0, column=0, sticky="nsew")
        content.columnconfigure(1, weight=1)

        header = ttk.Frame(content, style="Card.TFrame")
        header.grid(row=0, column=0, columnspan=3, sticky="we", pady=(0, 12))
        ttk.Label(header, text="Potato vs Stone", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(header, text="Pick an image, then run detection. Windows show original + mask.", style="Sub.TLabel").grid(row=1, column=0, sticky="w", pady=(2, 0))

        ttk.Label(content, text="Image path:").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=6)
        self.path_var = tk.StringVar()
        self.path_entry = ttk.Entry(content, textvariable=self.path_var)
        self.path_entry.grid(row=1, column=1, sticky="we", padx=(0, 8), pady=6)
        ttk.Button(content, text="Browse", command=self.browse).grid(row=1, column=2, sticky="e", pady=6)

        self.show_windows = tk.BooleanVar(value=True)
        ttk.Checkbutton(content, text="Show windows (orig + mask)", variable=self.show_windows).grid(row=2, column=1, columnspan=2, sticky="w", pady=4)

        actions = ttk.Frame(content, style="Card.TFrame")
        actions.grid(row=3, column=1, columnspan=2, sticky="w", pady=(8, 10))
        ttk.Button(actions, text="Run", style="Run.TButton", command=self.run_detection).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(actions, text="Clear", command=self.clear).grid(row=0, column=1)

        results_frame = tk.Frame(content, bg="#1e293b", relief=tk.FLAT, bd=0)
        results_frame.grid(row=4, column=0, columnspan=3, sticky="we", pady=(10, 0), ipady=8, ipadx=10)
        
        self.potatoes_label = tk.Label(results_frame, text="Potatoes: --", anchor="w", fg="#34d399", bg="#1e293b", font=("Segoe UI Semibold", 11))
        self.potatoes_label.grid(row=0, column=0, sticky="w", padx=5)
        
        self.stones_label = tk.Label(results_frame, text="Stones: --", anchor="w", fg="#f87171", bg="#1e293b", font=("Segoe UI Semibold", 11))
        self.stones_label.grid(row=0, column=1, sticky="w", padx=15)
        
        self.pct_label = tk.Label(results_frame, text="% Stones: --", anchor="w", fg="#fbbf24", bg="#1e293b", font=("Segoe UI Semibold", 11))
        self.pct_label.grid(row=0, column=2, sticky="w", padx=15)

        self.summary_var = tk.StringVar(value="Ready")
        self.status_label = tk.Label(content, textvariable=self.summary_var, anchor="w", fg=ACCENT, bg=BG, font=BASE_FONT)
        self.status_label.grid(row=5, column=0, columnspan=3, sticky="we", pady=(10, 0))

    def set_status(self, text, color=ACCENT):
        self.summary_var.set(text)
        self.status_label.configure(fg=color)

    def clear(self):
        self.path_var.set("")
        self.potatoes_label.config(text="Potatoes: --")
        self.stones_label.config(text="Stones: --")
        self.pct_label.config(text="% Stones: --")
        self.set_status("Ready", ACCENT)

    def browse(self):
        path = filedialog.askopenfilename(title="Select image", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if path:
            self.path_var.set(path)
            self.set_status("Ready", ACCENT)

    def run_detection(self):
        path = self.path_var.get().strip()
        if not path:
            self.set_status("Please select an image.", "#f87171")
            return
        if not os.path.isfile(path):
            self.set_status("File not found.", "#f87171")
            return

        self.set_status("Running...", SUB_FG)
        self.update_idletasks()

        try:
            potatoes, stones, pct_stones = detector.main(path, show=self.show_windows.get(), use_popup=False)
            self.potatoes_label.config(text=f"Potatoes: {potatoes}")
            self.stones_label.config(text=f"Stones: {stones}")
            self.pct_label.config(text=f"% Stones: {pct_stones:.1f}%")
            self.set_status("Done. Close the image windows to continue.", ACCENT)
        except Exception as e:
            self.set_status(f"Error: {e}", "#f87171")

def launch():
    app = App()
    app.mainloop()

if __name__ == "__main__":
    launch()
