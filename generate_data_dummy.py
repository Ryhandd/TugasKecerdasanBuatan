# Script pembuat data dummy Maverick Kost. Jalankan: python generate_data_dummy.py data
import random, csv, sys
random.seed(3)
out = sys.argv[1]
nama_l = ["Andre","Kevin","Rio","Fikri","Jeremy","Aldo","Rizky","Gabriel","Steven","Dimas","Yosua","Farel","Christian","Reza","Brian","Hendra","Rafael","Ilham","Marcel","Daniel"]
nama_p = ["Putri","Grace","Nadia","Cindy","Ayu","Sarah","Mega","Febby","Angel","Tasya","Indah","Vivian","Nurul","Jessica","Lia","Olivia","Siska","Della","Gita","Meilan"]
names = random.sample(nama_l+nama_p, 40) + [n+" "+s for n,s in zip(random.sample(nama_l+nama_p,20), ["P.","S.","M.","K.","T."]*4)]
rows=[]
for i,n in enumerate(names[:60]):
    status = random.choices(["Mahasiswa","Pekerja"],[0.8,0.2])[0]
    dana = random.choices(["Orang Tua","Sendiri","Beasiswa"],[0.6,0.25,0.15])[0] if status=="Mahasiswa" else "Sendiri"
    kamar = random.choice(["Standar","AC"])
    lama = random.choice(["< 6 bulan","6-12 bulan","> 12 bulan"])
    asal = random.choices(["Manado","Luar Manado (Sulut)","Luar Sulut"],[0.3,0.45,0.25])[0]
    risk = 0.08
    if dana=="Orang Tua": risk+=0.22
    if dana=="Beasiswa": risk+=0.35
    if status=="Pekerja": risk-=0.2
    if kamar=="AC": risk+=0.15
    if lama=="> 12 bulan": risk-=0.2
    if lama=="< 6 bulan": risk+=0.15
    if asal=="Luar Sulut": risk+=0.15
    label = "Terlambat" if random.random()<risk else "Tepat Waktu"
    rows.append([f"P{i+1:02d}",n,status,dana,kamar,lama,asal,label])
with open(out+"/data_penghuni.csv","w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["ID","Nama","Status","Sumber Dana","Tipe Kamar","Lama Tinggal","Asal Daerah","Status Pembayaran"]); w.writerows(rows)
calon=[("A1","Yohanes R.",2.5,12,4,1,5),("A2","Melisa T.",1.8,6,3,1,4),("A3","Bagas P.",3.0,12,5,2,4),("A4","Clara W.",1.5,3,3,1,3),("A5","Farhan A.",2.0,24,4,1,5),("A6","Natalia K.",1.2,12,2,1,3),("A7","Ricky L.",4.0,6,3,2,2),("A8","Sinta M.",2.2,12,5,1,4)]
with open(out+"/data_calon_penghuni.csv","w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["Kode","Nama","Kemampuan Bayar (juta/bln)","Rencana Lama Sewa (bulan)","Skor Riwayat Sewa (1-5)","Jumlah Penghuni Kamar","Kelengkapan Dokumen (1-5)"]); w.writerows(calon)
