import os

os.environ["YOLO_AUTOINSTALL"] = "False"

import cv2
import time
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
from ultralytics import YOLO


class SportsTrackingApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.geometry("1200x700")
        self.title("AI Pro Sports Tracker")
        ctk.set_appearance_mode("light")

        self.sports_config = {
            "Football": 32,
            "Golf": 32,
            "Hockey": 32,
            "Horse Racing": 17,
            "Ice Golf": 32,
        }
        self.model = YOLO("yolov8n.pt")
        self.selected_sport = ctk.StringVar(value="Football")

        self.running = False
        self.team1_count = 0
        self.team2_count = 0
        self.frame_count = 0
        self.prev_time = 0

        self.setup_ui()

    def setup_ui(self):
        try:
            bg_img = Image.open("D:/py/1.jpg").resize((1200, 700))
            self.bg_ctk = ctk.CTkImage(light_image=bg_img, size=(1200, 700))
            bg_label = ctk.CTkLabel(self, image=self.bg_ctk, text="")
            bg_label.place(relwidth=1, relheight=1)
        except Exception as e:
            print(f"Background Image Error: {e}")

        self.sidebar = ctk.CTkFrame(self, width=250, fg_color="white")
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

        ctk.CTkOptionMenu(
            self.sidebar,
            values=list(self.sports_config.keys()),
            variable=self.selected_sport,
        ).pack(pady=10)

        ctk.CTkButton(
            self.sidebar,
            text="Start Tracking",
            command=self.start_tracking,
            fg_color="#2ecc71",
        ).pack(pady=10)

        ctk.CTkButton(
            self.sidebar,
            text="Stop Tracking",
            command=self.stop_tracking,
            fg_color="#e74c3c",
        ).pack(pady=10)

        self.stats_label = ctk.CTkLabel(
            self.sidebar, text="Team 1: 0% | Team 2: 0%", font=("Arial", 16, "bold")
        )
        self.stats_label.pack(pady=30)

        self.fps_label = ctk.CTkLabel(self.sidebar, text="FPS: 0", font=("Arial", 14))
        self.fps_label.pack(pady=5)

        self.video_label = ctk.CTkLabel(self, text="")
        self.video_label.grid(row=0, column=1, padx=20, pady=20)

    def start_tracking(self):
        path = filedialog.askopenfilename()
        if not path:
            return
        self.cap = cv2.VideoCapture(path)
        self.running = True
        self.team1_count = 0
        self.team2_count = 0
        self.update_frame()

    def stop_tracking(self):
        self.running = False
        if hasattr(self, "cap"):
            self.cap.release()

    def update_frame(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop_tracking()
            return

        curr_time = time.time()
        fps = 1 / (curr_time - self.prev_time) if self.prev_time != 0 else 0
        self.prev_time = curr_time
        self.fps_label.configure(text=f"FPS: {int(fps)}")

        self.frame_count += 1
        ball_x = None

        results = self.model.predict(frame, conf=0.05, verbose=False)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if cls != 0:
                    ball_x = (x1 + x2) // 2
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        if ball_x:
            mid = frame.shape[1] // 2
            if ball_x < mid:
                self.team1_count += 1
            else:
                self.team2_count += 1

        total = self.team1_count + self.team2_count
        if total > 0:
            t1 = (self.team1_count / total) * 100
            self.stats_label.configure(
                text=f"Team 1: {t1:.1f}% | Team 2: {100 - t1:.1f}%"
            )
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ctk_img = ctk.CTkImage(light_image=img, size=(800, 450))
            self.video_label.configure(image=ctk_img, text="")

            self.after(1, self.update_frame)

        # ဒီအပိုင်းကို ဘယ်ဘက်အစွန်ဆုံး ကပ်ထားပါတယ် (ရှေ့မှာ Space လုံးဝမရှိပါ)
        if __name__ == "__main__":
         app = SportsTrackingApp()
         app.mainloop()