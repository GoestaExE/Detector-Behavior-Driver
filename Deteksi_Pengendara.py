import cv2
import threading
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk, ImageEnhance
from ultralytics import YOLO
from utils import alert_behavior
import time

# ==========================================================
# LOADING WINDOW
# ==========================================================
loading_root = tk.Tk()
loading_root.title("Memuat Sistem...")
loading_root.geometry("600x300")
loading_root.configure(bg="black")

label_loading = tk.Label(
    loading_root,
    text="Memuat Model AI...\nHarap tunggu...",
    font=("Arial", 22),
    bg="black",
    fg="white"
)
label_loading.pack(expand=True)

loading_root.update()

# Load YOLO model
time.sleep(1)
model = YOLO("runs/train/hasil_deddos_berwarna_nano_200/weights/best.pt")

loading_root.destroy()

# ==========================================================
# GUI UTAMA
# ==========================================================
root = tk.Tk()
root.title("Driver Behavior AI System")
root.attributes("-fullscreen", True)

running = False
night_mode = False
video_minimized = False
cap = None


# ==========================================================
# DETEKSI YOLO
# ==========================================================
def detection_loop():
    global running, cap, night_mode, video_minimized

    cap = cv2.VideoCapture(0)

    while running:
        ret, frame = cap.read()
        if not ret:
            continue

        # kurangi brightness saat night mode
        if night_mode:
            frame = cv2.convertScaleAbs(frame, alpha=0.8, beta=-30)

        results = model(frame)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = model.names[cls_id]

            color = (
                (0, 255, 0) if label == "fokus"
                else (0, 0, 255) if label == "tidur"
                else (0, 255, 255) if label == "mengantuk"
                else (255, 255, 0) if label == "tidak fokus"
                else (255, 255, 255)
            )

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            alert_behavior(label)

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)

        # Jika mode minimize → perkecil video
        if video_minimized:
            img = img.resize((400, 300))

        imgtk = ImageTk.PhotoImage(img)
        label_video.imgtk = imgtk
        label_video.configure(image=imgtk)

    cap.release()


# ==========================================================
# KONTROL BUTTON
# ==========================================================
def start_detection():
    global running
    if running:
        return
    running = True
    threading.Thread(target=detection_loop, daemon=True).start()


def stop_detection():
    global running
    running = False
    messagebox.showinfo("Info", "Deteksi dihentikan.")


def exit_app():
    global running
    running = False
    root.destroy()


def toggle_night_mode():
    global night_mode
    night_mode = not night_mode

    if night_mode:
        root.configure(bg="#000000")
        frame_buttons.configure(bg="#000000")
        label_video.configure(bg="black")
        btn_night.configure(text="Mode Siang", bg="#444444")
    else:
        root.configure(bg="#101010")
        frame_buttons.configure(bg="#101010")
        label_video.configure(bg="black")
        btn_night.configure(text="Mode Malam", bg="#5555aa")


def minimize_video():
    global video_minimized
    video_minimized = not video_minimized

    if video_minimized:
        btn_minimize.configure(text="Besarkan Video")
    else:
        btn_minimize.configure(text="Kecilkan Video")


def show_info():
    messagebox.showinfo(
        "Informasi Sistem",
        "Driver Safety AI Detection\n"
        "Model: YOLOv8\n"
        "Versi Sistem: 1.1\n"
        "Pembuat: Gusnanta"
    )


# ==========================================================
# GUI LAYOUT
# ==========================================================
root.configure(bg="#101010")

label_video = tk.Label(root, bg="black")
label_video.pack(fill="both", expand=True)

frame_buttons = tk.Frame(root, bg="#101010")
frame_buttons.pack(pady=20)

btn_start = tk.Button(frame_buttons, text="Mulai Deteksi",
                      font=("Arial", 24), width=15,
                      bg="#009900", fg="white",
                      command=start_detection)
btn_start.grid(row=0, column=0, padx=15)

btn_stop = tk.Button(frame_buttons, text="Stop",
                     font=("Arial", 24), width=10,
                     bg="#cc0000", fg="white",
                     command=stop_detection)
btn_stop.grid(row=0, column=1, padx=15)

btn_minimize = tk.Button(frame_buttons, text="Kecilkan Video",
                         font=("Arial", 24), width=14,
                         bg="#996600", fg="white",
                         command=minimize_video)
btn_minimize.grid(row=0, column=2, padx=15)

btn_night = tk.Button(frame_buttons, text="Mode Malam",
                      font=("Arial", 24), width=12,
                      bg="#5555aa", fg="white",
                      command=toggle_night_mode)
btn_night.grid(row=0, column=3, padx=15)

btn_info = tk.Button(frame_buttons, text="Info",
                     font=("Arial", 24), width=10,
                     bg="#0066cc", fg="white",
                     command=show_info)
btn_info.grid(row=0, column=4, padx=15)

btn_exit = tk.Button(frame_buttons, text="Keluar",
                     font=("Arial", 24), width=10,
                     bg="#333333", fg="white",
                     command=exit_app)
btn_exit.grid(row=0, column=5, padx=15)

root.mainloop()
