import time
import threading
from pathlib import Path
import pygame

pygame.mixer.init(frequency=44100)

BASE_DIR = Path(__file__).resolve().parent
SOUND_DIR = BASE_DIR / "sounds"

SOUND_MAP = {
    "tidur": SOUND_DIR / "tidur.ogg",
    "mengantuk": SOUND_DIR / "mengantuk.ogg",
    "tidak fokus": SOUND_DIR / "tidak_fokus.ogg",
}

VOLUME = {
    "tidur": 1.0,
    "mengantuk": 0.7,
    "tidak fokus": 0.6,
}

COOLDOWN = {
    "tidur": 3,
    "mengantuk": 2,
    "tidak fokus": 10,
}

_last_play = {"tidur": 0, "mengantuk": 0, "tidak fokus": 0}
_focus_start = None
_lock = threading.Lock()


def _play_sound(path: Path, volume: float):
    if not path.exists():
        print(f"[WARNING] Sound file missing: {path}")
        return

    def worker():
        try:
            s = pygame.mixer.Sound(str(path))
            s.set_volume(volume)
            s.play()
        except Exception as e:
            print(f"[Sound Error] {e}")

    threading.Thread(target=worker, daemon=True).start()


def alert_behavior(label: str):
    global _focus_start

    now = time.time()

    if label not in SOUND_MAP:
        with _lock:
            _focus_start = None
        return

    # Tidak fokus → tunggu 10 detik
    if label == "tidak fokus":
        with _lock:
            if _focus_start is None:
                _focus_start = now
                return
            elif now - _focus_start >= 10:
                _play_sound(SOUND_MAP[label], VOLUME[label])
                _last_play[label] = now
                _focus_start = None
        return

    # Mengantuk dan tidur → langsung bunyi (cooldown)
    if now - _last_play[label] >= COOLDOWN[label]:
        _play_sound(SOUND_MAP[label], VOLUME[label])
        _last_play[label] = now

    if label != "tidak fokus":
        with _lock:
            _focus_start = None
