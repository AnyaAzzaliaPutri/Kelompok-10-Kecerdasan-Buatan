"""Demo: python infer.py gambar_atau_video  -> hasil di runs/demo/"""
import sys
from pathlib import Path
from ultralytics import YOLO
model = YOLO("model/best.pt" if Path("model/best.pt").exists() else "runs/kendaraan/weights/best.pt")
for r in model.predict(sys.argv[1], imgsz=416, conf=0.25, save=True, stream=True, project=str(Path("runs").resolve()), name="demo", exist_ok=True):
    print([(model.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf)])
