import json, csv, platform, os, statistics, torch, ultralytics
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle as S
from reportlab.lib.utils import ImageReader
from reportlab.platypus import *
from reportlab.platypus.tableofcontents import TableOfContents
H=json.load(open("hasil_test.json")); D=json.load(open("dataset_stats.json"))
M=json.load(open("cm.json")); E=list(csv.DictReader(open("runs/kendaraan/results.csv")))
tm=[float(r["time"]) for r in E]; dt=statistics.median([y-x for x,y in zip(tm,tm[1:]) if y>x] or tm)
try:
    import psutil; ram=f"{psutil.virtual_memory().total/1024**3:.0f} GB RAM"
except ImportError: ram="-"
cpu=platform.processor() or platform.machine()
B=S("b",fontName="Times-Roman",fontSize=12,leading=12*1.15*1.2,alignment=4,firstLineIndent=1*cm,spaceAfter=6)
h1=S("h1",fontName="Times-Bold",fontSize=13,leading=17,spaceBefore=10,spaceAfter=8)
h2=S("h2",parent=h1,fontSize=12)
C=S("c",parent=B,alignment=1,firstLineIndent=0); T=S("t",parent=B,fontSize=10.5,leading=13,alignment=0,firstLineIndent=0,spaceAfter=0)
L=S("l",parent=B,firstLineIndent=-0.6*cm,leftIndent=0.6*cm,spaceAfter=3)
story=[]; n={"g":0,"t":0}
def P(*a): story.extend(Paragraph(x,B) for x in a)
def Li(*a): story.extend(Paragraph(f"{i}. {x}",L) for i,x in enumerate(a,1))
def H1(x): story.append(Paragraph(x,h1))
def H2(x): story.append(Paragraph(x,h2))
def Tb(title,rows,w):
    n["t"]+=1
    t=Table([[Paragraph(str(c),T) for c in r] for r in rows],colWidths=[x*cm for x in w],repeatRows=1)
    t.setStyle(TableStyle([("GRID",(0,0),(-1,-1),.5,colors.black),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dde4f5")),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story.append(KeepTogether([Paragraph(f"Tabel {n['t']}. {title}",C),t,Spacer(1,10)]))
def Fg(path,title,w=16):
    n["g"]+=1; iw,ih=ImageReader(path).getSize(); h=w*ih/iw
    if h>19: w*=19/h; h=19
    story.append(KeepTogether([Image(path,w*cm,h*cm),Paragraph(f"Gambar {n['g']}. {title}",C)]))
f=lambda x:f"{x:.3f}".replace(".",",")
pc=H["per_kelas"]; a=H["all"]; bl=H["baseline_coco"]; ft=H["finetune"]

H1("1. Pendahuluan dan Identifikasi Masalah")
H2("1.1 Latar Belakang")
P("Kamera semakin banyak dipakai untuk memantau jalan, baik yang terpasang di kendaraan maupun di titik tertentu seperti persimpangan. Rekaman tersebut baru bermanfaat jika objek di dalamnya dapat dikenali. Penghitungan kendaraan secara manual memakan waktu, melelahkan, dan hasilnya mudah berbeda antar pengamat, terutama saat lalu lintas padat.",
"Deteksi objek berbasis <i>deep learning</i> dapat menentukan sekaligus posisi (<i>bounding box</i>) dan jenis kendaraan pada satu citra. Kemampuan ini menjadi dasar bagi penghitungan volume lalu lintas, analisis komposisi jenis kendaraan, dan sistem bantuan pengemudi. Tantangannya ada pada kendaraan yang jauh sehingga tampak kecil, kendaraan yang saling menutupi, perubahan pencahayaan, serta kemiripan bentuk antar jenis, misalnya mobil dan van.",
"Project ini membangun detektor kendaraan dengan YOLOv8n yang di-<i>fine-tune</i> pada sebagian dataset KITTI. Model kecil dipilih agar pelatihan dan inferensi dapat dijalankan pada komputer tanpa GPU. Pengguna yang dituju adalah mahasiswa atau peneliti yang membutuhkan prototipe analisis lalu lintas. Hasilnya belum ditujukan untuk sistem yang menyangkut keselamatan.")
H2("1.2 Rumusan Masalah")
Li("Bagaimana membangun model <i>deep learning</i> untuk mendeteksi dan mengklasifikasikan car, van, dan truck pada citra jalan?",
"Seberapa baik kinerja model pada data test berdasarkan precision, recall, F1-score, mAP, dan confusion matrix?",
"Apakah <i>fine-tuning</i> memberi peningkatan dibandingkan model pralatih COCO tanpa penyesuaian?")
H2("1.3 Tujuan")
Li("Menyiapkan dataset tiga kelas kendaraan dengan pembagian train, validation, dan test yang terpisah.",
"Melatih YOLOv8n dengan pendekatan <i>transfer learning</i>.",
"Mengevaluasi model pada data test, menganalisis kesalahan, dan membandingkannya dengan baseline.")
H2("1.4 Batasan Masalah")
P("Kelas yang dideteksi hanya car, van, dan truck. Motor, sepeda, pejalan kaki, dan trem tidak termasuk. Data berasal dari jalan di Jerman, diambil pada siang hari, sehingga hasil tidak mewakili lalu lintas Indonesia. Masukan berupa citra diam berukuran 416 piksel; pelacakan antar frame dan penghitungan kendaraan unik tidak dibahas. Pelatihan dilakukan pada CPU dengan 600 citra latih.")

H1("2. Landasan Teori dan Studi Literatur")
H2("2.1 Neural Network dan Deep Learning")
P("<i>Artificial Neural Network</i> tersusun atas neuron yang menjumlahkan masukan berbobot lalu meneruskannya melalui fungsi aktivasi. Bobot diperbarui dengan <i>backpropagation</i> agar nilai <i>loss</i> mengecil. <i>Deep learning</i> menggunakan banyak lapisan sehingga fitur dipelajari bertahap, dari tepi dan warna pada lapisan awal hingga bentuk objek pada lapisan akhir.",
"<i>Convolutional Neural Network</i> (CNN) menggunakan filter kecil yang digeser pada citra. Bobot filter dipakai bersama di seluruh posisi, sehingga jumlah parameter jauh lebih sedikit daripada jaringan <i>fully connected</i> dan pola yang sama dapat dikenali di lokasi berbeda.")
H2("2.2 Deteksi Objek")
P("Deteksi objek menggabungkan lokalisasi dan klasifikasi. Detektor dua tahap seperti Faster R-CNN lebih dulu mengusulkan wilayah kandidat, kemudian mengklasifikasikannya [3]. Detektor satu tahap seperti YOLO [2] dan SSD [4] memprediksi kotak dan kelas dalam satu kali proses sehingga umumnya lebih cepat. YOLOv8 [8] merupakan detektor satu tahap tanpa <i>anchor</i> yang memisahkan cabang regresi kotak dan cabang klasifikasi. Varian <i>nano</i> adalah yang paling ringan.",
"<i>Feature Pyramid Network</i> [6] menggabungkan fitur dari beberapa resolusi. Gagasan ini membantu mendeteksi objek dengan ukuran yang beragam, hal yang penting pada citra jalan karena kendaraan jauh dan dekat muncul bersamaan.")
H2("2.3 Transfer Learning")
P("<i>Transfer learning</i> memakai bobot yang sudah belajar dari dataset besar sebagai titik awal. Fitur pada lapisan awal cenderung bersifat umum sehingga dapat dipakai ulang pada tugas lain [12]. Pada project ini bobot awal berasal dari dataset COCO [5]. Bagian <i>backbone</i> dibekukan dan hanya <i>neck</i> serta <i>head</i> yang dilatih, sehingga kebutuhan komputasi turun dan risiko <i>overfitting</i> pada data kecil berkurang.")
H2("2.4 Metrik Evaluasi")
P("<i>Intersection over Union</i> (IoU) adalah luas irisan dibagi luas gabungan antara kotak prediksi dan kotak asli. Prediksi dihitung benar (TP) jika kelasnya sesuai dan IoU minimal 0,5. <i>Precision</i> = TP/(TP+FP) menunjukkan seberapa banyak deteksi yang benar. <i>Recall</i> = TP/(TP+FN) menunjukkan seberapa banyak objek yang ditemukan. F1-score adalah rata-rata harmonik keduanya. <i>Average Precision</i> (AP) adalah luas di bawah kurva precision-recall, dan mAP adalah rata-rata AP seluruh kelas. mAP50 memakai IoU 0,5, sedangkan mAP50-95 merata-ratakan ambang 0,5 sampai 0,95 sehingga lebih menuntut ketepatan posisi kotak.")
H2("2.5 Penelitian Terdahulu dan Posisi Project")
Tb("Rujukan metode dan dataset terdahulu",[["Penelitian","Kontribusi","Kaitan dengan project"],
["Geiger dkk. [1]","Benchmark KITTI untuk persepsi berkendara","Sumber data"],
["Redmon dkk. [2]","Deteksi satu tahap (YOLO)","Dasar pendekatan"],
["Ren dkk. [3]","Faster R-CNN, detektor dua tahap","Alternatif yang tidak dipilih karena lebih berat"],
["Liu dkk. [4]","SSD, deteksi multi-skala satu tahap","Alternatif satu tahap"],
["Lin dkk. [5]","Dataset COCO","Bobot pralatih dan baseline"]],[3.5,6,6.5])
P("Perbedaan project ini terletak pada ruang lingkup: model teringan dilatih pada subset kecil tiga kelas dengan CPU, lalu dibandingkan langsung dengan model pralatih pada data test yang sama. Project ini tidak bertujuan menyaingi peringkat benchmark KITTI, dan angkanya tidak dapat dibandingkan dengan benchmark resmi karena protokol evaluasinya berbeda.")

H1("3. Dataset dan Pra-pemrosesan")
H2("3.1 Sumber dan Lisensi")
P("Dataset yang digunakan adalah KITTI 2D Object Detection [1] dalam format YOLO yang didistribusikan Ultralytics (arsip kitti.zip, sekitar 390 MB). Paket tersebut memuat 7.481 citra berlabel: 5.985 pada folder train dan 1.496 pada folder val. Lisensi KITTI adalah Creative Commons Attribution-NonCommercial-ShareAlike 3.0, sehingga pemakaian dibatasi untuk keperluan non-komersial dengan atribusi.")
H2("3.2 Seleksi Kelas dan Pembagian Data")
P("Dari delapan kelas asli, hanya car, van, dan truck yang dipertahankan. Citra tanpa ketiga kelas tersebut dibuang, lalu citra diacak dengan <i>seed</i> 42. Data train dan validation diambil dari folder train asli, sedangkan data test diambil dari folder val asli. Dengan cara ini tidak ada citra yang muncul di dua subset.")
tot=lambda k:D[k]["car"]+D[k]["van"]+D[k]["truck"]
Tb("Distribusi data",[["Subset","Citra","Car","Van","Truck","Total objek"]]+[[k,D[k]["images"],D[k]["car"],D[k]["van"],D[k]["truck"],tot(k)] for k in D],[3,2.4,2.4,2.4,2.4,3])
P("Rasio yang dipakai adalah 600 : 150 : 200 citra atau sekitar 63% : 16% : 21%. Jumlah latih dibatasi agar pelatihan selesai pada CPU. Porsi test dibuat cukup besar agar evaluasi tidak bergantung pada terlalu sedikit sampel, terutama untuk kelas minoritas.",
"Data tidak seimbang: car mencakup sekitar 87% objek latih, sedangkan truck hanya sekitar 4%. Tidak dilakukan <i>oversampling</i> maupun pembobotan kelas, sehingga dampaknya terlihat pada hasil per kelas dan dibahas di Bab 6.")
H2("3.3 Pra-pemrosesan dan Augmentasi")
P("Setiap baris label berisi indeks kelas, titik tengah, lebar, dan tinggi kotak yang dinormalisasi ke rentang 0-1. Citra asli berukuran sekitar 1242 x 375 piksel diubah ke sisi panjang 416 piksel dengan rasio tetap dan diberi <i>padding</i>. Nilai piksel dinormalisasi ke 0-1.",
"Augmentasi hanya diterapkan pada data train: <i>mosaic</i> (dimatikan pada 10 epoch terakhir), perubahan HSV (h 0,015; s 0,7; v 0,4), translasi 0,1, skala 0,5, dan pembalikan horizontal dengan peluang 0,5. Validation dan test tidak diaugmentasi.")

H1("4. Perancangan Sistem dan Arsitektur Model")
H2("4.1 Alur Sistem"); Fg("gambar/alur.png","Diagram alur sistem")
P("Data disaring dan dibagi sebelum pelatihan. Validation dipakai untuk memantau proses dan memilih bobot terbaik. Data test hanya dipakai pada evaluasi akhir dan tidak memengaruhi pilihan <i>hyperparameter</i>.")
H2("4.2 Arsitektur"); Fg("gambar/arsitektur.png","Arsitektur ringkas YOLOv8n (disusun ulang)")
Tb("Komponen utama model",[["Komponen","Fungsi"],["Conv","Konvolusi, batch normalization, dan aktivasi SiLU"],["C2f","Menggabungkan beberapa jalur fitur agar aliran gradien lebih baik"],["SPPF","Max pooling bertingkat untuk memperluas cakupan konteks"],["PAN-FPN","Menggabungkan fitur dari resolusi tinggi dan rendah"],["Head","Tiga skala (stride 8, 16, 32) dengan cabang kotak dan kelas terpisah"]],[3,13])
P("Masukan model berupa citra RGB, sedangkan keluarannya berupa daftar kotak, kelas, dan skor keyakinan. Model memiliki sekitar 3,14 juta parameter dan 130 lapisan menurut ringkasan Ultralytics, dengan beban komputasi 8,8 GFLOPs pada masukan acuan 640 piksel. Lapisan 0-9 (<i>backbone</i> termasuk SPPF) dibekukan.")
H2("4.3 Fungsi Aktivasi, Loss, dan Optimizer")
P("Aktivasi tersembunyi menggunakan SiLU, f(x) = x . sigmoid(x), yang halus dan tidak langsung memotong nilai negatif. Skor kelas dihitung dengan sigmoid. Total <i>loss</i> terdiri atas CIoU untuk ketepatan kotak [10] dengan bobot 7,5; <i>binary cross-entropy</i> untuk klasifikasi dengan bobot 0,5; dan <i>Distribution Focal Loss</i> [11] dengan bobot 1,5. Optimizer yang dipakai AdamW [9] karena memisahkan <i>weight decay</i> dari pembaruan gradien dan stabil untuk <i>fine-tuning</i> singkat. Hasil akhir disaring dengan <i>Non-Maximum Suppression</i> (NMS) untuk membuang kotak ganda.")

H1("5. Implementasi dan Skenario Eksperimen")
H2("5.1 Lingkungan")
Tb("Perangkat keras dan lunak",[["Komponen","Spesifikasi"],["Prosesor",f"{cpu}, {os.cpu_count()} core, pelatihan di CPU"],["Memori",ram],["Sistem",f"{platform.system()} {platform.release()}, Python {platform.python_version()}"],["Framework",f"PyTorch {torch.__version__} [7], Ultralytics {ultralytics.__version__} [8]"]],[4,12])
H2("5.2 Hyperparameter")
Tb("Konfigurasi pelatihan",[["Parameter","Nilai","Alasan"],["Bobot awal","yolov8n.pt (COCO)","Transfer learning"],["Epoch","20","Sesuai batas komputasi"],["Batch","16","Muat pada memori"],["Ukuran citra","416","Mempercepat pelatihan di CPU"],["Freeze","10 lapisan","Mengurangi komputasi"],["Learning rate","0,001, turun linear ke 1%","Perubahan bobot bertahap"],["Warmup","3 epoch","Menstabilkan awal latihan"],["Weight decay","0,0005","Regularisasi"],["Seed","42","Dapat diulang"]],[4,5,7])
H2("5.3 Proses Training dan Validasi")
P(f"Pelatihan dapat dilanjutkan dari <i>checkpoint</i> terakhir (last.pt). Waktu satu epoch sekitar {dt:.0f} detik. Setelah setiap epoch, model diuji pada data validation. Bobot dengan nilai gabungan mAP terbaik disimpan sebagai best.pt.")
H2("5.4 Skenario Perbandingan")
P("Baseline adalah YOLOv8n pralatih COCO tanpa pelatihan tambahan. COCO tidak memiliki kelas van, sehingga perbandingan yang adil dilakukan sebagai deteksi satu kelas 'kendaraan'. Prediksi car, bus, dan truck dari baseline serta car, van, dan truck dari model <i>fine-tune</i> dianggap kendaraan. Keduanya diuji pada 200 citra test yang sama dengan NMS IoU 0,6. Precision, recall, dan F1 dihitung pada ambang skor 0,25.")
H2("5.5 Cara Menjalankan")
Li("pip install -r requirements.txt","python prepare_data.py /path/ke/kitti","python train.py","python evaluate.py","python plots.py","python laporan.py","python infer.py foto_jalan.jpg")

H1("6. Hasil, Evaluasi, dan Analisis")
H2("6.1 Kurva Training dan Validation"); Fg("gambar/kurva.png","Kurva loss dan metrik selama 20 epoch")
P(f"Ketiga <i>loss</i> train turun dan metrik validation cenderung naik walaupun berfluktuasi. Pada epoch {len(E)}, mAP50 validation mencapai {f(float(E[-1]['metrics/mAP50(B)']))} dan mAP50-95 {f(float(E[-1]['metrics/mAP50-95(B)']))}. <i>Loss</i> validation tidak naik kembali, sehingga tidak terlihat tanda <i>overfitting</i> yang jelas. Metrik yang masih meningkat di akhir menunjukkan model belum sepenuhnya konvergen (<i>underfitting</i> ringan) dan masih mungkin membaik dengan epoch tambahan. Nilai <i>loss</i> validation di awal yang sempat tinggi wajar karena model baru menyesuaikan <i>head</i> ke tiga kelas.")
H2("6.2 Metrik pada Data Test")
Tb("Hasil model fine-tune pada data test",[["Kelas","Precision","Recall","F1","mAP50","mAP50-95"]]+[[k]+[f(v[x]) for x in ("P","R","F1","mAP50","mAP5095")] for k,v in pc.items()]+[["Rata-rata",f(a["P"]),f(a["R"]),f(2*a["P"]*a["R"]/(a["P"]+a["R"])),f(a["mAP50"]),f(a["mAP5095"])]],[3,2.6,2.6,2.4,2.6,2.8])
P(f"Nilai mAP50 keseluruhan {f(a['mAP50'])} dan mAP50-95 {f(a['mAP5095'])}. Precision dan recall pada tabel ini diambil Ultralytics pada titik F1 terbaik. Kelas car jauh lebih baik daripada dua kelas lain. Hal ini sejalan dengan jumlah data latihnya yang paling banyak. Selisih antara mAP50 dan mAP50-95 menunjukkan bahwa objek sering ditemukan, tetapi kotaknya belum selalu presisi. F1 rata-rata dihitung dari precision dan recall rata-rata.")
H2("6.3 Confusion Matrix"); Fg("gambar/cm.png","Confusion matrix data test (skor 0,25; kolom = label asli)",11)
col=lambda j:sum(r[j] for r in M); nm=["car","van","truck"]
P(" ".join(f"Dari {col(j)} objek {nm[j]}, {M[j][j]} dikenali benar, {M[3][j]} tidak terdeteksi, dan {col(j)-M[j][j]-M[3][j]} tertukar dengan kelas lain." for j in range(3)),
f"Deteksi yang jatuh pada latar berjumlah {M[0][3]} car, {M[1][3]} van, dan {M[2][3]} truck. Sebagian mungkin kendaraan yang pada KITTI ditandai DontCare atau tidak dilabeli; area itu tidak diabaikan dalam evaluasi ini dan dugaan ini belum diperiksa satu per satu. Confusion matrix Ultralytics memakai aturan pencocokan sendiri, sehingga angkanya tidak persis sama dengan precision dan recall di atas.")
H2("6.4 Perbandingan dengan Baseline")
Tb("Deteksi satu kelas 'kendaraan' pada data test",[["Model","Precision","Recall","F1","AP50"],["Baseline COCO"]+[f(bl[x]) for x in ("P","R","F1","AP50")],["Fine-tune KITTI"]+[f(ft[x]) for x in ("P","R","F1","AP50")]],[5,2.7,2.7,2.7,2.7])
P(f"<i>Fine-tuning</i> menaikkan AP50 dari {f(bl['AP50'])} menjadi {f(ft['AP50'])} dan recall dari {f(bl['R'])} menjadi {f(ft['R'])}, dengan precision yang sedikit lebih tinggi. Artinya model lebih banyak menemukan kendaraan tanpa menambah banyak salah deteksi secara proporsional. Sebagian peningkatan juga dapat berasal dari penyesuaian terhadap cara pelabelan KITTI, termasuk van yang tidak punya padanan di COCO.")
H2("6.5 Analisis Berdasarkan Ukuran Objek")
rows=[["Tinggi kotak (citra asli)","Jumlah","Recall baseline","Recall fine-tune"]]
for k,(h,t) in bl["recall_ukuran"].items():
    h2_,t2=ft["recall_ukuran"][k]; rows.append([k.replace("<","&lt;").replace(">","&gt;"),t,f(h/t),f(h2_/t2)])
Tb("Recall menurut ukuran objek",rows,[5,2.5,4,4])
rc=[ft["recall_ukuran"][k][0]/ft["recall_ukuran"][k][1] for k in ft["recall_ukuran"]]
P(f"Recall model <i>fine-tune</i> untuk objek kecil, sedang, dan besar berturut-turut {f(rc[0])}, {f(rc[1])}, dan {f(rc[2])}. Objek kecil paling sulit, terutama karena lebar citra turun dari sekitar 1242 menjadi 416 piksel sehingga kendaraan setinggi 30 piksel tinggal sekitar 10 piksel.")
H2("6.6 Contoh Prediksi"); Fg("gambar/contoh.png","Empat citra pertama data test (tidak dipilih manual)",12.5)
P("Kendaraan yang dekat umumnya terdeteksi. Objek yang jauh mendapat skor rendah, dan beberapa kendaraan kecil di ujung jalan tidak terdeteksi. Ini konsisten dengan Tabel recall menurut ukuran.")
H2("6.7 Kecepatan, Kekuatan, dan Kelemahan")
P(f"Waktu inferensi yang tercatat sekitar {H['speed_ms']['inference']:.0f} ms per citra pada CPU di atas, belum termasuk membaca berkas. Angka ini diukur pada mode evaluasi dan dapat berbeda di komputer lain. Kekuatan model adalah ukurannya kecil, dapat berjalan tanpa GPU, dan cukup andal untuk mobil berukuran sedang hingga besar. Kelemahannya pada kendaraan kecil, kelas van dan truck, serta kondisi di luar data latih.")

H1("7. Kesimpulan, Keterbatasan, dan Pengembangan")
H2("7.1 Kesimpulan")
Li("Detektor car, van, dan truck berhasil dibangun dengan YOLOv8n melalui <i>transfer learning</i> pada 600 citra KITTI.",
f"Pada data test, model memperoleh precision {f(a['P'])}, recall {f(a['R'])}, mAP50 {f(a['mAP50'])}, dan mAP50-95 {f(a['mAP5095'])}. Car menjadi kelas terbaik, van dan truck masih lemah.",
f"Pada deteksi kendaraan secara umum, <i>fine-tuning</i> meningkatkan AP50 dari {f(bl['AP50'])} menjadi {f(ft['AP50'])} dibanding baseline COCO.")
H2("7.2 Keterbatasan")
P("Data latih kecil dan tidak seimbang. Data hanya mewakili jalan Jerman pada siang hari; motor yang dominan di Indonesia tidak dideteksi. Citra KITTI berasal dari rekaman berurutan, sehingga adegan yang mirip mungkin tersebar di subset berbeda walaupun berkasnya tidak sama. Kondisi ini dapat membuat hasil test terlalu optimistis. Hanya satu kali percobaan dengan satu <i>seed</i>, dan belum dilakukan pencarian <i>hyperparameter</i>.")
H2("7.3 Dampak dan Risiko")
P("Kesalahan deteksi dapat membuat hitungan lalu lintas bias, sehingga hasil model tidak boleh menjadi satu-satunya dasar keputusan. Citra jalan juga dapat memuat wajah dan pelat nomor. Penerapan nyata perlu pengaburan data pribadi, pembatasan akses, dan izin pengambilan gambar.")
H2("7.4 Pengembangan")
Li("Menambah data latih dan epoch, serta memakai ukuran citra 640 atau lebih pada GPU.","Menambah contoh van dan truck, atau melakukan <i>oversampling</i>.","Mengumpulkan data jalan Indonesia, termasuk motor, bus, kondisi malam dan hujan.","Membuka sebagian <i>backbone</i> pada tahap <i>fine-tuning</i> kedua dan menambahkan pelacakan untuk penghitungan kendaraan.")

H1("Pembagian Kerja")
AG=[("Anya Azzalia Putri","312310183","Koordinator, studi literatur, dan dokumentasi","Bab 1 dan 2"),
("Pamuji Raharjo","312310720","Dataset dan pra-pemrosesan","Bab 3"),
("Rahmat Unsar","312310442","Perancangan model dan training","Bab 4 dan 5"),
("Muhammad Rizqy","312310415","Pengujian, evaluasi, dan demonstrasi","Bab 6")]
Tb("Pembagian kerja anggota",[["Nama / NIM","Peran","Bagian laporan"]]+[[f"{n_} / {i}",p,b] for n_,i,p,b in AG],[6,7,3])

story.append(PageBreak()); H1("Daftar Pustaka")
for r in ["A. Geiger, P. Lenz, and R. Urtasun, \"Are we ready for autonomous driving? The KITTI vision benchmark suite,\" in <i>Proc. CVPR</i>, 2012, pp. 3354-3361.",
"J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, \"You only look once: Unified, real-time object detection,\" in <i>Proc. CVPR</i>, 2016, pp. 779-788.",
"S. Ren, K. He, R. Girshick, and J. Sun, \"Faster R-CNN: Towards real-time object detection with region proposal networks,\" <i>IEEE TPAMI</i>, vol. 39, no. 6, pp. 1137-1149, 2017.",
"W. Liu et al., \"SSD: Single shot multibox detector,\" in <i>Proc. ECCV</i>, 2016, pp. 21-37.",
"T.-Y. Lin et al., \"Microsoft COCO: Common objects in context,\" in <i>Proc. ECCV</i>, 2014, pp. 740-755.",
"T.-Y. Lin et al., \"Feature pyramid networks for object detection,\" in <i>Proc. CVPR</i>, 2017, pp. 2117-2125.",
"A. Paszke et al., \"PyTorch: An imperative style, high-performance deep learning library,\" in <i>Proc. NeurIPS</i>, 2019.",
"G. Jocher, A. Chaurasia, and J. Qiu, \"Ultralytics YOLOv8,\" 2023. https://github.com/ultralytics/ultralytics",
"I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in <i>Proc. ICLR</i>, 2019.",
"Z. Zheng et al., \"Distance-IoU loss: Faster and better learning for bounding box regression,\" in <i>Proc. AAAI</i>, 2020, pp. 12993-13000.",
"X. Li et al., \"Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection,\" in <i>Proc. NeurIPS</i>, 2020.",
"J. Yosinski, J. Clune, Y. Bengio, and H. Lipson, \"How transferable are features in deep neural networks?\" in <i>Proc. NeurIPS</i>, 2014."]:
    n.setdefault("r",0); n["r"]+=1; story.append(Paragraph(f"[{n['r']}] {r}",L))
H1("Lampiran")
P("Lampiran disertakan dalam berkas ZIP: kode sumber, README, daftar berkas tiap subset, model terlatih (best.pt), konfigurasi (args.yaml), catatan training (results.csv), dan hasil test (hasil_test.json).")

class Doc(SimpleDocTemplate):
    def afterFlowable(s,fl):
        if isinstance(fl,Paragraph) and fl.style.name in ("h1","h2"): s.notify("TOCEntry",(int(fl.style.name=="h2"),fl.getPlainText(),s.page-3))
kel=Table([["No","Nama","NIM","Peran"]]+[[str(k),Paragraph(x[0],T),x[1],Paragraph(x[2],T)] for k,x in enumerate(AG,1)],colWidths=[1.2*cm,4.6*cm,2.8*cm,7*cm])
kel.setStyle(TableStyle([("GRID",(0,0),(-1,-1),.5,colors.black),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dde4f5")),("FONTNAME",(0,0),(-1,-1),"Times-Roman"),("FONTNAME",(0,0),(-1,0),"Times-Bold"),("FONTSIZE",(0,0),(-1,-1),10.5),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(0,0),(0,-1),"CENTER")]))
cover=[Spacer(1,2*cm)]+[Paragraph(x,C) for x in ["<b>LAPORAN PROJECT KECERDASAN BUATAN (TIF701)</b>","<b>DETEKSI OBJEK KENDARAAN PADA CITRA JALAN MENGGUNAKAN DEEP LEARNING</b>"]]+[Spacer(1,2.5*cm),Paragraph("Disusun oleh (Kelas I231D):",C),kel,Spacer(1,3*cm)]+[Paragraph(x,C) for x in ["Dosen Pengampu: Donny Maulana, S.Kom., M.M.S.I.","PROGRAM STUDI S1 TEKNIK INFORMATIKA","UNIVERSITAS PELITA BANGSA","2026"]]
toc=TableOfContents(dotsMinLevel=0)
toc.levelStyles=[S("toc1",fontName="Times-Bold",fontSize=11,leading=12.5,spaceBefore=1,rightIndent=1*cm),S("toc2",fontName="Times-Roman",fontSize=10.5,leading=12.5,leftIndent=0.8*cm,rightIndent=1*cm)]
def num(c,d):
    if d.page>3: c.setFont("Times-Roman",11); c.drawCentredString(A4[0]/2,1.3*cm,str(d.page-3))
m=2.5*cm
Doc("Laporan_Deteksi_Kendaraan.pdf",pagesize=A4,leftMargin=m,rightMargin=m,topMargin=m,bottomMargin=m).multiBuild(cover+[PageBreak(),Paragraph("DAFTAR ISI",C),toc,PageBreak()]+story,onLaterPages=num)