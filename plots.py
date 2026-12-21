"""Grafik training, confusion matrix (test), diagram alur dan arsitektur."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, numpy as np
from pathlib import Path
from ultralytics import YOLO
Path("gambar").mkdir(exist_ok=True)
d=pd.read_csv("runs/kendaraan/results.csv")
fig,ax=plt.subplots(2,2,figsize=(10,6.5))
for a,(t,cols) in zip(ax.flat,[("Box loss",["train/box_loss","val/box_loss"]),("Classification loss",["train/cls_loss","val/cls_loss"]),("DFL loss",["train/dfl_loss","val/dfl_loss"]),("Metrik validation",["metrics/mAP50(B)","metrics/mAP50-95(B)","metrics/precision(B)","metrics/recall(B)"])]):
    for c in cols: a.plot(d.epoch,d[c],label=c.replace("metrics/","").replace("(B)",""))
    a.set_title(t); a.set_xlabel("epoch"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("gambar/kurva.png",dpi=150); plt.close()
m=YOLO("runs/kendaraan/weights/best.pt").val(data="data/data.yaml",split="test",imgsz=416,device="cpu",workers=0,plots=True,conf=0.25,project=str(Path("runs").resolve()),name="test_cm",exist_ok=True,verbose=False)
M=m.confusion_matrix.matrix.astype(int); __import__("json").dump(M.tolist(),open("cm.json","w")); n=["car","van","truck","background"]
plt.figure(figsize=(5.5,4.5)); plt.imshow(M/np.maximum(M.sum(0),1),cmap="Blues")
for i in range(4):
    for j in range(4): plt.text(j,i,M[i,j],ha="center",va="center",color="black" if M[i,j]/max(M[:,j].sum(),1)<0.6 else "white")
plt.xticks(range(4),n); plt.yticks(range(4),n); plt.xlabel("Label asli"); plt.ylabel("Prediksi"); plt.tight_layout(); plt.savefig("gambar/cm.png",dpi=150); plt.close()
print(M)
def chain(name,steps,cols):
    rows=(len(steps)+cols-1)//cols; fig,ax=plt.subplots(figsize=(10,1.4*rows)); ax.axis("off"); ax.set_xlim(0,cols); ax.set_ylim(-rows,0)
    pos=[((i%cols if (i//cols)%2==0 else cols-1-i%cols)+.5, -(i//cols)-.5) for i in range(len(steps))]
    for p,q in zip(pos,pos[1:]):
        dx,dy=q[0]-p[0],q[1]-p[1]; s=(p[0]+np.sign(dx)*.43,p[1]+np.sign(dy)*.32); e=(q[0]-np.sign(dx)*.43,q[1]-np.sign(dy)*.32)
        ax.annotate("",xy=e,xytext=s,arrowprops=dict(arrowstyle="->"))
    for (x,y),t in zip(pos,steps): ax.text(x,y,t,ha="center",va="center",fontsize=10,bbox=dict(boxstyle="round,pad=0.6",fc="#e8eefc",ec="#345"))
    plt.savefig(f"gambar/{name}.png",dpi=160,bbox_inches="tight"); plt.close()
chain("alur",["Dataset KITTI","Filter 3 kelas\nkendaraan","Split train/val/test\n600/150/200","Augmentasi\n(mosaic, HSV, flip)","Fine-tuning\nYOLOv8n","Pilih best.pt\n(validation)","Evaluasi\ndata test","Demo inferensi"],4)
chain("arsitektur",["Input\n416x416x3","Backbone (beku)\nConv + C2f","SPPF","Neck PAN-FPN\nupsample + concat","Head deteksi\nstride 8, 16, 32","Cabang box (DFL)\n+ cabang kelas","NMS","Output\nbox, kelas, skor"],4)
