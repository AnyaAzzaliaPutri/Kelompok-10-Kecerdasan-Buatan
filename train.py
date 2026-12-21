"""Fine-tuning YOLOv8n (backbone dibekukan). Otomatis melanjutkan dari checkpoint.
Jalankan: python train.py            (CHUNK=detik untuk berhenti sementara)"""
import os, sys, time
from pathlib import Path
from ultralytics import YOLO
T0 = time.time(); CHUNK = float(os.getenv("CHUNK", 0))
last = Path("runs/kendaraan/weights/last.pt").resolve()
model = YOLO(str(last) if last.exists() else "yolov8n.pt")
mark = [T0]
def pause(tr):
    now = time.time(); dur = now - mark[0]; mark[0] = now
    if CHUNK and tr.epoch + 1 < tr.epochs and time.time() - T0 + dur * 1.1 > CHUNK:
        print("PAUSE after epoch", tr.epoch + 1); sys.stdout.flush(); os._exit(0)
model.add_callback("on_model_save", pause)
if last.exists():
    model.train(resume=True)
else:
    model.train(data=str(Path("data/data.yaml").resolve()), epochs=20, imgsz=416, batch=16, freeze=10,
                optimizer="AdamW", lr0=0.001, seed=42, device="cpu", workers=0,
                project=str(Path("runs").resolve()), name="kendaraan", exist_ok=True)
