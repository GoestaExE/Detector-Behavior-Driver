import matplotlib.pyplot as plt
import pandas as pd

# Contoh data simulasi
data = {
    "waktu": ["10:00", "10:01", "10:02", "10:03"],
    "fokus": [10, 8, 6, 5],
    "mengantuk": [0, 2, 3, 4]
}

df = pd.DataFrame(data)

plt.plot(df["waktu"], df["fokus"], label="Fokus")
plt.plot(df["waktu"], df["mengantuk"], label="Mengantuk")
plt.xlabel("Waktu")
plt.ylabel("Jumlah Deteksi")
plt.title("Grafik Perilaku Pengemudi")
plt.legend()
plt.show()
