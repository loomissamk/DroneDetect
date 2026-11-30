#!/usr/bin/env python3
# ScannerWithModel.py
# Live IQ signal scanner with multi-brand drone/RC classification (7-class CNN).
# v3: uses best_model_v3.pt (Kaggle-trained DroneCNN), sweep control, tracking + intercede.

import os
import sys
import csv
import subprocess
from datetime import datetime, timezone
from collections import deque

import numpy as np
from scipy import signal

from PyQt5 import QtWidgets, QtCore
from PyQt5.QtGui import QPalette, QColor
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

import torch
import torch.nn as nn
import torch.nn.functional as F

# ====================== CONFIG ======================
DEFAULT_START_FREQ = 10e6
DEFAULT_END_FREQ   = 6e9
STEP_SIZE          = 1e6
SAMPLE_RATE        = 20e6
RECORD_SECS        = 0.2
GAIN               = 20
THRESHOLD_DB       = -50
TMP_FILE           = "temp_iq.raw"
CSV_LOG_FILE       = "signal_log.csv"
TRACK_LOG_FILE     = "tracks.csv"
MODEL_PATH         = os.environ.get("MODEL_PATH", "best_model_v3.pt")

# Confidence gates for "confirmed" identification
CONFIDENCE_MIN = 0.50
MARGIN_MIN     = 0.10
TOPK_TO_LOG    = 2

# GPU/CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ===================== LABELS =======================
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from brand_kb import KAGGLE_LABELS as drone_labels, NUM_CLASSES
except Exception:
    from class_ontology import labels as _ontology_labels  # canonical ontology: do not maintain a local label array
    drone_labels = _ontology_labels()
    NUM_CLASSES = 7

# ===================== MODEL ========================
class DroneCNN(nn.Module):
    """Must match train_v3.py architecture exactly."""
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, 15, stride=2, padding=7), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, 11, padding=5), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.1),
            nn.Conv1d(32, 64, 11, stride=2, padding=5), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.15),
            nn.Conv1d(64, 128, 7, stride=2, padding=3), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(128, 256, 5, stride=2, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 3, padding=1), nn.BatchNorm1d(256), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

model = DroneCNN(NUM_CLASSES).to(device)
state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
model.load_state_dict(state_dict, strict=True)
print(f"[loader] Loaded {NUM_CLASSES}-class Kaggle-trained DroneCNN (strict=True)")
model.eval()

MODEL_N = 16384  # training sample length (Kaggle dataset)

# ===================== UI/Plot ======================
class PlotCanvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(15, 5), facecolor='black')
        self.ax_psd = self.fig.add_subplot(131, facecolor='black')
        self.ax_const = self.fig.add_subplot(132, facecolor='black')
        self.ax_waterfall = self.fig.add_subplot(133, facecolor='black')
        super().__init__(self.fig)
        self.setParent(parent)
        self.waterfall_buffer = deque(maxlen=100)

    def update_plot(self, iq_data, freq_hz):
        self.ax_psd.clear()
        f_axis, Pxx = signal.welch(iq_data, fs=SAMPLE_RATE, nperseg=2048)
        self.ax_psd.plot(f_axis, Pxx, color='lime')
        self.ax_psd.set_title(f"PSD @ {freq_hz/1e6:.2f} MHz", color='white')
        self.ax_psd.set_xlabel("Hz", color='white')
        self.ax_psd.set_ylabel("Power", color='white')
        self.ax_psd.tick_params(colors='white')
        self.ax_psd.grid(True, color='gray')

        self.ax_const.clear()
        iq_down = iq_data[::5]
        self.ax_const.plot(iq_down.real, iq_down.imag, '.', alpha=0.3, color='lime')
        self.ax_const.set_title("IQ Constellation", color='white')
        self.ax_const.set_xlabel("I", color='white')
        self.ax_const.set_ylabel("Q", color='white')
        scale = max(0.1, min(np.max(np.abs(iq_down)) * 1.2, 2.0))
        self.ax_const.set_xlim(-scale, scale)
        self.ax_const.set_ylim(-scale, scale)
        self.ax_const.tick_params(colors='white')
        self.ax_const.grid(True, color='gray')

        self.ax_waterfall.clear()
        spectrum = np.abs(np.fft.fftshift(np.fft.fft(iq_data)))**2
        spectrum_db = 10 * np.log10(spectrum + 1e-12)
        self.waterfall_buffer.append(spectrum_db.astype(np.float32))
        wf_matrix = np.vstack(self.waterfall_buffer)
        self.ax_waterfall.imshow(
            wf_matrix, aspect='auto', origin='lower', cmap='viridis',
            extent=[-SAMPLE_RATE/2, SAMPLE_RATE/2, 0, len(wf_matrix)]
        )
        self.ax_waterfall.set_title("Waterfall", color='white')
        self.ax_waterfall.set_xlabel("Freq Offset (Hz)", color='white')
        self.ax_waterfall.set_ylabel("Time", color='white')
        self.ax_waterfall.tick_params(colors='white')
        self.draw()

# ================== SCAN THREAD =====================
class SignalScanner(QtCore.QThread):
    signal_detected = QtCore.pyqtSignal(np.ndarray, float)
    status_update   = QtCore.pyqtSignal(str)
    track_update    = QtCore.pyqtSignal(dict)

    def __init__(self, canvas, start_freq=DEFAULT_START_FREQ, end_freq=DEFAULT_END_FREQ):
        super().__init__()
        self.canvas = canvas
        self.running = False
        self.paused = False
        self.last_freq_displayed = None
        self.start_freq = start_freq
        self.end_freq = end_freq
        self.tracks = {}

    def classify(self, iq):
        """Run model on IQ buffer; returns (label, p1, p2) or (None, 0, 0)."""
        re = iq.real[:MODEL_N]
        im = iq.imag[:MODEL_N]
        if re.size < 1024:
            return None, 0.0, 0.0
        tensor = torch.tensor(np.stack((re, im)), dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = F.softmax(model(tensor), dim=1)[0]
        topk_prob, topk_idx = torch.topk(probs, k=min(TOPK_TO_LOG, probs.shape[0]), dim=0)
        p1 = float(topk_prob[0].item())
        c1 = int(topk_idx[0].item())
        p2 = float(topk_prob[1].item()) if topk_prob.size(0) > 1 else 0.0
        if p1 >= CONFIDENCE_MIN and (p1 - p2) >= MARGIN_MIN:
            return drone_labels[c1], p1, p2
        return None, p1, p2

    def run(self):
        self.running = True
        current_freq = self.start_freq

        with open(CSV_LOG_FILE, 'w', newline='') as log_file, \
             open(TRACK_LOG_FILE, 'w', newline='') as track_file:
            writer = csv.writer(log_file)
            writer.writerow([
                "Timestamp","Frequency (Hz)","Power (dB)","Detected",
                "PredClassIdx","PredLabel","Top1Prob","Top2Prob"
            ])
            twriter = csv.writer(track_file)
            twriter.writerow(["Timestamp","Frequency (Hz)","Label","Hits","FirstSeen","LastSeen","Power (dB)"])

            while self.running:
                if self.paused:
                    self.msleep(100)
                    continue

                if current_freq > self.end_freq:
                    current_freq = self.start_freq

                freq = current_freq
                current_freq += STEP_SIZE
                self.status_update.emit(f"Scanning {freq/1e6:.2f} MHz")
                iq = self.record_iq(freq)
                if iq is None or len(iq) == 0:
                    continue

                power = 10 * np.log10(np.mean(np.abs(iq)**2) + 1e-12)
                detected = power > THRESHOLD_DB
                timestamp = datetime.now(timezone.utc).isoformat()
                predicted_class = -1
                label = ""
                p1 = 0.0
                p2 = 0.0

                if detected and freq != self.last_freq_displayed:
                    label, p1, p2 = self.classify(iq)
                    if label:
                        predicted_class = drone_labels.index(label)
                    else:
                        label = "Uncertain/Unknown"

                    if label and label != "Noise":
                        trk = self.tracks.get(freq)
                        if trk is None:
                            trk = {"label": label, "first_seen": timestamp,
                                   "last_seen": timestamp, "hits": 0, "power_db": power}
                            self.tracks[freq] = trk
                        trk["label"] = label
                        trk["last_seen"] = timestamp
                        trk["hits"] += 1
                        trk["power_db"] = power
                        self.track_update.emit({"freq": freq, **trk})

                    self.status_update.emit(
                        f"Signal @ {freq/1e6:.2f} MHz | Power: {power:.2f} dB | "
                        f"Class: {label} | p1={p1:.2f} p2={p2:.2f}"
                    )
                    self.canvas.update_plot(iq, freq)
                    self.last_freq_displayed = freq

                writer.writerow([
                    timestamp, int(freq), round(power, 2), "Yes" if detected else "No",
                    predicted_class, (label if predicted_class != -1 else ""),
                    round(p1, 4), round(p2, 4)
                ])
                log_file.flush()

    def record_iq(self, freq_hz):
        samples = int(SAMPLE_RATE * RECORD_SECS)
        cmd = [
            "hackrf_transfer",
            "-r", TMP_FILE,
            "-f", str(int(freq_hz)),
            "-s", str(int(SAMPLE_RATE)),
            "-g", str(GAIN),
            "-n", str(samples)
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (FileNotFoundError, OSError):
            return None
        if not os.path.exists(TMP_FILE):
            return None
        raw = np.fromfile(TMP_FILE, dtype=np.int8)
        try:
            os.remove(TMP_FILE)
        except Exception:
            pass
        if len(raw) < 2:
            return None
        i = raw[::2].astype(np.float32)
        q = raw[1::2].astype(np.float32)
        return (i + 1j * q) / 128.0

    def stop(self):
        self.running = False

    def toggle_pause(self):
        self.paused = not self.paused

# ===================== MAIN UI ======================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DroneDetect v3 — Multi-Brand RF Scanner (Kaggle-trained)")
        self.setGeometry(100, 100, 1400, 700)

        self.canvas = PlotCanvas(self)
        self.setCentralWidget(self.canvas)

        self.status_label = QtWidgets.QLabel("Status: Idle")
        self.start_btn = QtWidgets.QPushButton("Start")
        self.pause_btn = QtWidgets.QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.freq_input = QtWidgets.QLineEdit()
        self.freq_input.setPlaceholderText("Enter range (e.g. 100m-400m or 2.4g-2.5g)")
        self.intercede_btn = QtWidgets.QPushButton("Intercede")
        self.intercede_btn.setEnabled(False)
        self.track_label = QtWidgets.QLabel("Tracks: 0")

        self.start_btn.clicked.connect(self.start_scan)
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.intercede_btn.clicked.connect(self.intercede)

        toolbar = self.addToolBar("Controls")
        toolbar.addWidget(self.freq_input)
        toolbar.addWidget(self.status_label)
        toolbar.addWidget(self.start_btn)
        toolbar.addWidget(self.pause_btn)
        toolbar.addWidget(self.intercede_btn)
        toolbar.addWidget(self.track_label)

        self.thread = None

        palette = QPalette()
        palette.setColor(QPalette.Window, QColor(30, 30, 30))
        palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
        palette.setColor(QPalette.Base, QColor(25, 25, 25))
        palette.setColor(QPalette.Text, QColor(255, 255, 255))
        palette.setColor(QPalette.Button, QColor(40, 40, 40))
        palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
        self.setPalette(palette)

    def parse_freq_range(self):
        txt = self.freq_input.text().strip().lower()
        if '-' in txt:
            try:
                left, right = txt.split('-')
                left_val  = float(left[:-1])  * (1e9 if 'g' in left  else 1e6)
                right_val = float(right[:-1]) * (1e9 if 'g' in right else 1e6)
                return left_val, right_val
            except Exception:
                pass
        return DEFAULT_START_FREQ, DEFAULT_END_FREQ

    def start_scan(self):
        if self.thread and self.thread.isRunning():
            return
        start, end = self.parse_freq_range()
        self.thread = SignalScanner(self.canvas, start_freq=start, end_freq=end)
        self.thread.status_update.connect(self.status_label.setText)
        self.thread.track_update.connect(self.on_track)
        self.thread.start()

    def on_track(self, trk):
        n = len(self.thread.tracks) if self.thread else 0
        self.track_label.setText(f"Tracks: {n} | Last: {trk['label']} @ {trk['freq']/1e6:.1f} MHz (hits={trk['hits']})")
        self.intercede_btn.setEnabled(True)

    def intercede(self):
        if not self.thread or not self.thread.tracks:
            return
        trk = max(self.thread.tracks.values(), key=lambda t: t["power_db"])
        freq = trk["freq"]
        msg = (f"[intercede] {datetime.now(timezone.utc).isoformat()} "
               f"target={trk['label']} freq={freq/1e6:.2f} MHz power={trk['power_db']:.1f} dB hits={trk['hits']}")
        print(msg, flush=True)
        with open("intercede_log.txt", "a") as f:
            f.write(msg + "\n")
        try:
            noise = np.random.randint(-127, 128, 2 * int(SAMPLE_RATE * 0.5), dtype=np.int8)
            noise.tofile("jam_burst.raw")
            subprocess.run([
                "hackrf_transfer", "-t", "jam_burst.raw",
                "-f", str(int(freq)), "-s", str(int(SAMPLE_RATE)), "-g", str(GAIN)
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            self.status_label.setText(f"Interceded: jam burst @ {freq/1e6:.2f} MHz ({trk['label']})")
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            self.status_label.setText(f"Intercede logged (no TX hw): {trk['label']} @ {freq/1e6:.2f} MHz")

    def toggle_pause(self):
        if self.thread:
            self.thread.toggle_pause()
            if self.thread.paused:
                self.status_label.setText("Status: Paused")
                self.pause_btn.setText("Resume")
            else:
                self.status_label.setText("Status: Scanning...")
                self.pause_btn.setText("Pause")

    def closeEvent(self, event):
        if self.thread:
            self.thread.stop()
        event.accept()

# ====================== BOOT =======================
if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
