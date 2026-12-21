"""Membuat subset KITTI 3 kelas kendaraan (car, van, truck). Seed tetap agar dapat diulang.
Train/val diambil dari folder train asli, test dari folder val asli (tidak tumpang tindih).
Jalankan: python prepare_data.py /path/ke/kitti"""
import random, shutil, sys, json, collections
from pathlib import Path
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "../kitti"); OUT = Path("data").resolve()
random.seed(42)
def labels(split, stem):
    f = SRC/"labels"/split/f"{stem}.txt"
    return [l for l in f.read_text().split("\n") if l and l.split()[0] in ("0","1","2")] if f.exists() else []
def pool(split):
    p = [i for i in sorted((SRC/"images"/split).glob("*.png")) if labels(split, i.stem)]
    random.shuffle(p); return p
tr, te = pool("train"), pool("val")
sets = {"train": ("train", tr[:600]), "val": ("train", tr[600:750]), "test": ("val", te[:200])}
stats = {}
for name, (src, files) in sets.items():
    (OUT/"images"/name).mkdir(parents=True, exist_ok=True); (OUT/"labels"/name).mkdir(parents=True, exist_ok=True)
    c = collections.Counter()
    for im in files:
        l = labels(src, im.stem); c.update(x.split()[0] for x in l)
        shutil.copy(im, OUT/"images"/name/im.name)
        (OUT/"labels"/name/f"{im.stem}.txt").write_text("\n".join(l) + "\n")
    stats[name] = {"images": len(files), "car": c["0"], "van": c["1"], "truck": c["2"]}
(OUT/"data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: car\n  1: van\n  2: truck\n")
json.dump(stats, open("dataset_stats.json","w"), indent=1); print(stats)
