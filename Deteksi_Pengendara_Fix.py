import cv2
import threading
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
from utils import alert_behavior
import time

# ==========================================================
# LOADING WINDOW
# ==========================================================
loading_root = tk.Tk()
loading_root.title("Memuat Sistem...")
loading_root.geometry("500x250")
loading_root.configure(bg="black")

label_loading = tk.Label(
    loading_root,
    text="Memuat Model AI...\nHarap tunggu...",
    font=("Arial", 20),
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
root.geometry("1024x600")  # resolusi layar touchscreen
root.attributes("-fullscreen", True)

running = False
night_mode = False
video_minimized = False

# Ukuran layar
screen_w = 1024
screen_h = 600

# Ukuran video (biar pas)
video_w = 1024
video_h = 520    # sisakan ruang untuk tombol bagian bawah

canvas = tk.Canvas(root, width=video_w, height=video_h, bg="black", highlightthickness=0)
canvas.pack()

# ==========================================================
# DETEKSI YOLO
# ==========================================================
def detection_loop():
    global running, video_minimized

    cap = cv2.VideoCapture(0)

    while running:
        ret, frame = cap.read()
        if not ret:
            continue

        # Night mode → turunkan brightness
        if night_mode:
            frame = cv2.convertScaleAbs(frame, alpha=0.8, beta=-40)

        results = model(frame)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = model.names[cls_id]

            # warna label sesuai kondisi
            color = (
                (0, 255, 0) if label == "fokus"
                else (0, 0, 255) if label == "tidur"
                else (0, 255, 255) if label == "mengantuk"
                else (255, 255, 0) if label == "tidak fokus"
                else (255, 255, 255)
            )

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            alert_behavior(label)

        # Resize video agar pas ke canvas
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if video_minimized:
            frame = cv2.resize(frame, (400, 250))
        else:
            frame = cv2.resize(frame, (video_w, video_h))

        img = Image.fromarray(frame)
        imgtk = ImageTk.PhotoImage(img)
        canvas.imgtk = imgtk
        canvas.create_image(video_w//2, video_h//2, image=imgtk, anchor="center")

    cap.release()

# ==========================================================
# BUTTON FUNCTIONS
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
        root.configure(bg="black")
        frame_buttons.configure(bg="black")
        btn_night.configure(text="Mode Siang")
    else:
        root.configure(bg="#202020")
        frame_buttons.configure(bg="#202020")
        btn_night.configure(text="Mode Malam")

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
        "Model: YOLOv8 Nano\n"
        "Versi Sistem: 1.1\n"
        "Pembuat: Gusnanta"
    )

# ==========================================================
# LAYOUT BUTTON
# ==========================================================
frame_buttons = tk.Frame(root, bg="#202020", height=80)
frame_buttons.pack(fill="x")

btn_start = tk.Button(frame_buttons, text="Mulai",
                      font=("Arial", 18), width=10,
                      bg="#28a745", fg="white",
                      command=start_detection)
btn_start.pack(side="left", padx=10, pady=10)

btn_stop = tk.Button(frame_buttons, text="Stop",
                     font=("Arial", 18), width=10,
                     bg="#dc3545", fg="white",
                     command=stop_detection)
btn_stop.pack(side="left", padx=10, pady=10)

btn_minimize = tk.Button(frame_buttons, text="Kecilkan Video",
                         font=("Arial", 18), width=12,
                         bg="#ffc107", fg="black",
                         command=minimize_video)
btn_minimize.pack(side="left", padx=10, pady=10)

btn_night = tk.Button(frame_buttons, text="Mode Malam",
                      font=("Arial", 18), width=12,
                      bg="#007bff", fg="white",
                      command=toggle_night_mode)
btn_night.pack(side="left", padx=10, pady=10)

btn_info = tk.Button(frame_buttons, text="Info",
                     font=("Arial", 18), width=10,
                     bg="#17a2b8", fg="white",
                     command=show_info)
btn_info.pack(side="left", padx=10, pady=10)

btn_exit = tk.Button(frame_buttons, text="Keluar",
                     font=("Arial", 18), width=10,
                     bg="#6c757d", fg="white",
                     command=exit_app)
btn_exit.pack(side="right", padx=10, pady=10)

root.mainloop()
