"""Evaluasi pada data test: metrik per kelas, baseline COCO (deteksi 'kendaraan'), recall per ukuran, contoh prediksi."""
import json, numpy as np, cv2
from pathlib import Path
from ultralytics import YOLO
p = "runs/kendaraan/weights/best.pt"
best = YOLO(p if Path(p).exists() else "model/best.pt"); base = YOLO("yolov8n.pt")
m = best.val(data="data/data.yaml", split="test", imgsz=416, device="cpu", workers=0, plots=True, project=str(Path("runs").resolve()), name="test", exist_ok=True)
R = {"per_kelas": {}, "all": dict(zip(["P","R","mAP50","mAP5095"], map(float, m.box.mean_results())))}
for i, c in enumerate(m.box.ap_class_index):
    p, r, a, b = m.box.class_result(i); R["per_kelas"][m.names[int(c)]] = dict(P=float(p), R=float(r), F1=float(2*p*r/(p+r+1e-9)), mAP50=float(a), mAP5095=float(b))
R["speed_ms"] = m.speed
def iou(a, b):
    x1=np.maximum(a[0],b[:,0]); y1=np.maximum(a[1],b[:,1]); x2=np.minimum(a[2],b[:,2]); y2=np.minimum(a[3],b[:,3])
    I=np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None)
    return I/((a[2]-a[0])*(a[3]-a[1])+(b[:,2]-b[:,0])*(b[:,3]-b[:,1])-I+1e-9)
def gts(im):
    h,w = cv2.imread(str(im)).shape[:2]; out=[]
    for l in Path(f"data/labels/test/{im.stem}.txt").read_text().split("\n"):
        if l:
            _,x,y,bw,bh = map(float,l.split()); out.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
    return np.array(out)
def agnostic(model, classes):
    rec=[]; n=0; size={"kecil (<40 px)":[0,0],"sedang (40-100 px)":[0,0],"besar (>100 px)":[0,0]}
    for im in sorted(Path("data/images/test").glob("*.png")):
        g=gts(im); n+=len(g); used=np.zeros(len(g),bool); hit25=np.zeros(len(g),bool)
        r=model.predict(str(im),imgsz=416,conf=0.001,iou=0.6,classes=classes,agnostic_nms=True,device="cpu",verbose=False)[0]
        for box,s in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy()):
            v=iou(box,g); v[used]=0; j=int(v.argmax()); tp=v[j]>=0.5
            if tp: used[j]=True; hit25[j]=s>=0.25
            rec.append((float(s),bool(tp)))
        for b,h in zip(g,hit25):
            k=list(size)[0 if b[3]-b[1]<40 else 1 if b[3]-b[1]<=100 else 2]; size[k][0]+=int(h); size[k][1]+=1
    rec.sort(reverse=True); tp=np.cumsum([t for _,t in rec]); prec=tp/np.arange(1,len(rec)+1); rc=tp/n
    env=np.maximum.accumulate(prec[::-1])[::-1]
    ap=float(np.mean([env[np.searchsorted(rc,x)] if x<=rc[-1] else 0 for x in np.linspace(0,1,101)]))
    k=sum(s>=0.25 for s,_ in rec); P=float(tp[k-1]/k); Rc=float(tp[k-1]/n)
    return dict(P=P,R=Rc,F1=2*P*Rc/(P+Rc),AP50=ap,recall_ukuran=size)
R["baseline_coco"]=agnostic(base,[2,5,7]); R["finetune"]=agnostic(best,None)
json.dump(R,open("hasil_test.json","w"),indent=1); print(json.dumps(R,indent=1))
demo=sorted(Path("data/images/test").glob("*.png"))[:4]; Path("contoh").mkdir(exist_ok=True)
for i,im in enumerate(demo):
    best.predict(str(im),imgsz=416,conf=0.25,device="cpu",verbose=False)[0].save(f"contoh/pred_{i+1}.jpg")

Path("gambar").mkdir(exist_ok=True)
cv2.imwrite("gambar/contoh.png", np.vstack([cv2.resize(cv2.imread(f"contoh/pred_{i}.jpg"),(1242,375)) for i in range(1,5)]))
