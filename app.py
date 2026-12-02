"""
Sistem Pendukung Keputusan Maverick Kost
Mitra : Maverick Kost (dekat Politeknik Negeri Manado)
Algoritma :
  1. SAW (Simple Additive Weighting) -> seleksi / ranking calon penghuni
  2. Naive Bayes (kategorikal)       -> prediksi status pembayaran penghuni
  3. C4.5 (pohon keputusan)          -> aturan IF-THEN status pembayaran penghuni
"""
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"
LABEL = "Status Pembayaran"
FITUR_NB = ["Status", "Sumber Dana", "Tipe Kamar", "Lama Tinggal", "Asal Daerah"]
WARNA = {"Tepat Waktu": "#16A34A", "Terlambat": "#DC2626", "Diterima": "#16A34A", "Cadangan": "#94A3B8"}


# ================================================================ DATA
@st.cache_data
def load_csv(nama: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / nama)


def ambil_data(key: str, nama_file: str) -> pd.DataFrame:
    if key not in st.session_state:
        st.session_state[key] = load_csv(nama_file).copy()
    return st.session_state[key]


def bagi_data(df: pd.DataFrame, rasio_uji: float, seed: int):
    uji = df.sample(frac=rasio_uji, random_state=seed)
    return df.drop(uji.index), uji


# ================================================================ SAW
def hitung_saw(df: pd.DataFrame, kriteria: list, bobot: dict, jenis: dict):
    X = df[kriteria].astype(float)
    R = pd.DataFrame(index=X.index)
    for k in kriteria:
        R[k] = X[k] / X[k].max() if jenis[k] == "Benefit" else X[k].min() / X[k]
    total_bobot = sum(bobot.values())
    w = {k: bobot[k] / total_bobot for k in kriteria}
    V = R.mul(pd.Series(w))
    hasil = df[["Kode", "Nama"]].copy()
    hasil["Nilai Preferensi (V)"] = V.sum(axis=1).round(4)
    hasil = hasil.sort_values("Nilai Preferensi (V)", ascending=False).reset_index(drop=True)
    hasil.insert(0, "Ranking", range(1, len(hasil) + 1))
    return R.round(4), V.round(4), w, hasil


# ================================================================ NAIVE BAYES
def latih_nb(df: pd.DataFrame):
    """Prior P(C) dan likelihood P(x|C) dengan Laplace smoothing."""
    kelas = sorted(df[LABEL].unique())
    prior = {c: (df[LABEL] == c).sum() / len(df) for c in kelas}
    likelihood = {}
    for f in FITUR_NB:
        nilai_unik = sorted(df[f].unique())
        likelihood[f] = {
            c: {v: ((df[df[LABEL] == c][f] == v).sum() + 1) / ((df[LABEL] == c).sum() + len(nilai_unik))
                for v in nilai_unik}
            for c in kelas
        }
    return kelas, prior, likelihood


def prediksi_nb(data: dict, kelas, prior, likelihood):
    skor, rincian = {}, {}
    for c in kelas:
        p = prior[c]
        langkah = [(f"P({c})", prior[c])]
        for f in FITUR_NB:
            tabel = likelihood[f][c]
            pv = tabel.get(data[f], 1 / (len(tabel) + 1))  # nilai baru -> smoothing minimal
            p *= pv
            langkah.append((f"P({f} = {data[f]} | {c})", pv))
        skor[c] = p
        rincian[c] = langkah
    total = sum(skor.values())
    posterior = {c: skor[c] / total for c in kelas}
    return max(skor, key=skor.get), skor, posterior, rincian


def evaluasi_nb(df: pd.DataFrame, rasio_uji: float, seed: int):
    latih, uji = bagi_data(df, rasio_uji, seed)
    kelas, prior, lk = latih_nb(latih)
    pred = [prediksi_nb(r[FITUR_NB].to_dict(), kelas, prior, lk)[0] for _, r in uji.iterrows()]
    uji = uji.assign(Prediksi=pred)
    akurasi = (uji["Prediksi"] == uji[LABEL]).mean()
    cm = pd.crosstab(uji[LABEL], uji["Prediksi"], rownames=["Aktual"], colnames=["Prediksi"])
    return len(latih), uji, akurasi, cm


# ================================================================ C4.5
def entropy(seri: pd.Series) -> float:
    n = len(seri)
    if n == 0:
        return 0.0
    return max(0.0, -sum((c / n) * math.log2(c / n) for c in seri.value_counts() if c > 0))


def hitung_gain(df: pd.DataFrame, atribut: list):
    """Tabel perhitungan satu node: entropy tiap nilai, gain, split info, gain ratio."""
    kelas = sorted(df[LABEL].unique())
    n, e_total = len(df), entropy(df[LABEL])
    baris = [{"Atribut": "TOTAL", "Nilai": "", "Jumlah": n,
              **{c: int((df[LABEL] == c).sum()) for c in kelas},
              "Entropy": e_total, "Gain": None, "Split Info": None, "Gain Ratio": None}]
    ringkas = {}
    for a in atribut:
        gain, split = e_total, 0.0
        sub_baris = []
        for v, sub in df.groupby(a):
            p = len(sub) / n
            e = entropy(sub[LABEL])
            gain -= p * e
            split -= p * math.log2(p)
            sub_baris.append({"Atribut": a, "Nilai": v, "Jumlah": len(sub),
                              **{c: int((sub[LABEL] == c).sum()) for c in kelas},
                              "Entropy": e, "Gain": None, "Split Info": None, "Gain Ratio": None})
        ratio = gain / split if split > 0 else 0.0
        ringkas[a] = {"Gain": gain, "Split Info": split, "Gain Ratio": ratio}
        baris.append({"Atribut": a, "Nilai": "", "Jumlah": None, **{c: None for c in kelas},
                      "Entropy": None, **ringkas[a]})
        baris.extend(sub_baris)
    return e_total, pd.DataFrame(baris), ringkas


def bangun_c45(df, atribut, kriteria="Gain Ratio", max_depth=3, min_sampel=4):
    """Membangun pohon C4.5 (atribut kategorikal). Log perhitungan setiap node ikut disimpan."""
    log = []

    def mayoritas(d):
        return d[LABEL].value_counts().idxmax()

    def buat(d, attrs, depth, jalur):
        dist = d[LABEL].value_counts().to_dict()
        node = {"n": len(d), "dist": dist, "label": mayoritas(d), "jalur": jalur}
        if d[LABEL].nunique() == 1 or not attrs or depth >= max_depth or len(d) < min_sampel:
            node["daun"] = True
            return node
        e_total, tabel, ringkas = hitung_gain(d, attrs)
        terbaik = max(attrs, key=lambda a: (ringkas[a][kriteria], ringkas[a]["Gain"]))
        if ringkas[terbaik]["Gain"] <= 1e-9:
            node["daun"] = True
            return node
        node_id = len(log) + 1
        log.append({"id": node_id, "jalur": jalur, "n": len(d), "entropy": e_total,
                    "tabel": tabel, "terpilih": terbaik, "ringkas": ringkas})
        node.update({"daun": False, "atribut": terbaik, "id": node_id, "anak": {}})
        sisa = [a for a in attrs if a != terbaik]
        for v, sub in d.groupby(terbaik):
            node["anak"][v] = buat(sub, sisa, depth + 1, jalur + [(terbaik, v)])
        return node

    return buat(df, list(atribut), 0, []), log


def prediksi_c45(pohon, data: dict):
    node, jalur = pohon, []
    while not node["daun"]:
        v = data.get(node["atribut"])
        if v not in node["anak"]:
            break  # nilai tidak dikenal -> pakai mayoritas node ini
        jalur.append((node["atribut"], v))
        node = node["anak"][v]
    return node["label"], jalur, node


def aturan_c45(pohon):
    hasil = []

    def jalan(node):
        if node["daun"]:
            kondisi = " AND ".join(f"{a} = {v}" for a, v in node["jalur"]) or "(semua data)"
            yakin = node["dist"].get(node["label"], 0) / node["n"]
            hasil.append({"Aturan": f"IF {kondisi}", "THEN": node["label"],
                          "Jumlah Data": node["n"], "Keyakinan": yakin})
            return
        for anak in node["anak"].values():
            jalan(anak)

    jalan(pohon)
    return pd.DataFrame(hasil)


def dot_c45(pohon) -> str:
    baris = ['digraph G {', 'graph [rankdir=LR, bgcolor="transparent", nodesep=0.18, ranksep=0.7];',
             'node [fontname="Helvetica", fontsize=13, style="rounded,filled", shape=box, penwidth=1.3, margin="0.15,0.06"];',
             'edge [fontname="Helvetica", fontsize=12, color="#64748B", fontcolor="#334155"];']
    hitung = [0]

    def nama():
        hitung[0] += 1
        return f"n{hitung[0]}"

    def tulis(node):
        nid = nama()
        rincian = " | ".join(f"{k}: {v}" for k, v in sorted(node["dist"].items()))
        if node["daun"]:
            warna = "#DCFCE7" if node["label"] == "Tepat Waktu" else "#FEE2E2"
            garis = WARNA.get(node["label"], "#334155")
            baris.append(f'{nid} [label="{node["label"]}\\n({rincian})", fillcolor="{warna}", color="{garis}"];')
        else:
            baris.append(f'{nid} [label="Node {node["id"]}\\n{node["atribut"]}?\\n({rincian})", '
                         f'fillcolor="#E0E7FF", color="#4F46E5", shape=box];')
            for v, anak in node["anak"].items():
                aid = tulis(anak)
                baris.append(f'{nid} -> {aid} [label=" {v} "];')
        return nid

    tulis(pohon)
    baris.append("}")
    return "\n".join(baris)


def evaluasi_c45(df, rasio_uji, seed, kriteria, max_depth, min_sampel):
    latih, uji = bagi_data(df, rasio_uji, seed)
    pohon, _ = bangun_c45(latih, FITUR_NB, kriteria, max_depth, min_sampel)
    pred = [prediksi_c45(pohon, r[FITUR_NB].to_dict())[0] for _, r in uji.iterrows()]
    uji = uji.assign(Prediksi=pred)
    akurasi = (uji["Prediksi"] == uji[LABEL]).mean()
    cm = pd.crosstab(uji[LABEL], uji["Prediksi"], rownames=["Aktual"], colnames=["Prediksi"])
    return len(latih), uji, akurasi, cm


@st.cache_data(show_spinner=False)
def pohon_cache(df, kriteria, max_depth, min_sampel):
    return bangun_c45(df, FITUR_NB, kriteria, max_depth, min_sampel)


@st.cache_data(show_spinner="Membandingkan model...")
def banding_model(df, rasio, kriteria, max_depth, min_sampel, ulang=30):
    return pd.DataFrame([{"Seed": s, "Naive Bayes": evaluasi_nb(df, rasio, s)[2],
                          "C4.5": evaluasi_c45(df, rasio, s, kriteria, max_depth, min_sampel)[2]}
                         for s in range(ulang)])


def tabel_tampil(tabel: pd.DataFrame) -> pd.DataFrame:
    """Format tabel perhitungan node: angka bulat untuk jumlah, 4 desimal untuk metrik, kosong untuk None."""
    out = tabel.copy().astype(object)
    for kol in out.columns:
        if kol in ("Atribut", "Nilai"):
            continue
        bulat = kol not in ("Entropy", "Gain", "Split Info", "Gain Ratio")
        out[kol] = [("" if v is None or pd.isna(v) else (f"{int(v)}" if bulat else f"{float(v):.4f}"))
                    for v in tabel[kol]]
    return out


# ================================================================ UI HELPERS
CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(135deg, #312E81 0%, #4F46E5 55%, #0EA5E9 100%);
       color: #fff; padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.4rem;}
.hero h1 {color: #fff; font-size: 1.85rem; margin: 0 0 .35rem 0; padding: 0;}
.hero p {color: #E0E7FF; margin: 0; font-size: 1rem;}
.hero .tag {display:inline-block; background: rgba(255,255,255,.18); padding: .2rem .7rem;
            border-radius: 999px; font-size: .8rem; margin-bottom: .7rem;}
.kartu {background:#fff; border:1px solid #E5E7EB; border-radius:14px; padding:1.1rem 1.2rem; height:100%;}
.kartu .ikon {font-size:1.6rem;}
.kartu h4 {margin:.4rem 0 .3rem 0; font-size:1.05rem;}
.kartu p {color:#475569; font-size:.92rem; margin:0;}
.angka {background:#fff; border:1px solid #E5E7EB; border-radius:14px; padding:.9rem 1.1rem;}
.angka .lbl {color:#64748B; font-size:.82rem;}
.angka .val {font-size:1.7rem; font-weight:700; color:#1E1B4B;}
.hasil {border-radius:14px; padding:1.1rem 1.3rem; margin:.4rem 0 1rem 0; border:1px solid;}
.hasil.ok {background:#F0FDF4; border-color:#86EFAC;}
.hasil.bad {background:#FEF2F2; border-color:#FCA5A5;}
.hasil .judul {font-size:.85rem; color:#475569;}
.hasil .isi {font-size:1.6rem; font-weight:700;}
.hasil.ok .isi {color:#15803D;} .hasil.bad .isi {color:#B91C1C;}
.langkah {color:#4F46E5; font-weight:600; font-size:.8rem; text-transform:uppercase; letter-spacing:.06em;}
section[data-testid="stSidebar"] {background:#F8FAFC;}
div[data-testid="stTabs"] button p {font-size:.95rem;}
</style>
"""


def hero(judul, sub, tag="Maverick Kost · Politeknik Negeri Manado"):
    st.markdown(f'<div class="hero"><span class="tag">{tag}</span><h1>{judul}</h1><p>{sub}</p></div>',
                unsafe_allow_html=True)


def angka(kolom, label, nilai):
    kolom.markdown(f'<div class="angka"><div class="lbl">{label}</div><div class="val">{nilai}</div></div>',
                   unsafe_allow_html=True)


def kotak_hasil(judul, isi, keterangan, baik=True):
    st.markdown(f'<div class="hasil {"ok" if baik else "bad"}"><div class="judul">{judul}</div>'
                f'<div class="isi">{isi}</div><div class="judul">{keterangan}</div></div>',
                unsafe_allow_html=True)


def langkah(teks):
    st.markdown(f'<div class="langkah">{teks}</div>', unsafe_allow_html=True)


def warnai(df, kolom):
    def gaya(v):
        w = WARNA.get(v)
        return f"color: {w}; font-weight: 600" if w else ""
    return df.style.map(gaya, subset=kolom)


def grafik_cm(cm: pd.DataFrame):
    data = cm.reset_index().melt(id_vars="Aktual", var_name="Prediksi", value_name="Jumlah")
    dasar = alt.Chart(data).encode(x=alt.X("Prediksi:N", title="Prediksi", axis=alt.Axis(labelAngle=0, orient="top")),
                                   y=alt.Y("Aktual:N", title="Aktual"))
    kotak = dasar.mark_rect(cornerRadius=6).encode(
        color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues"), legend=None))
    teks = dasar.mark_text(fontSize=18, fontWeight="bold").encode(
        text="Jumlah:Q", color=alt.condition("datum.Jumlah > 3", alt.value("white"), alt.value("#1E293B")))
    return (kotak + teks).properties(height=220)


def form_penghuni(prefix, df):
    cols = st.columns(len(FITUR_NB))
    data = {}
    for i, f in enumerate(FITUR_NB):
        data[f] = cols[i].selectbox(f, sorted(df[f].unique()), key=f"{prefix}{i}")
    return data


# ================================================================ HALAMAN
def halaman_beranda():
    df_calon, df_penghuni = st.session_state["calon"], st.session_state["penghuni"]
    hero("Sistem Pendukung Keputusan Maverick Kost",
         "Membantu pengelola kost memilih calon penghuni secara objektif dan mengantisipasi keterlambatan pembayaran sewa.")
    c1, c2, c3, c4 = st.columns(4)
    angka(c1, "Calon penghuni", len(df_calon))
    angka(c2, "Data historis penghuni", len(df_penghuni))
    angka(c3, "Penghuni tepat waktu", f"{(df_penghuni[LABEL] == 'Tepat Waktu').mean():.0%}")
    angka(c4, "Algoritma", "3")

    st.write("")
    st.subheader("Masalah di mitra")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown('<div class="kartu"><div class="ikon">🧑‍🎓</div><h4>Seleksi calon penghuni masih subjektif</h4>'
                    '<p>Saat awal semester peminat lebih banyak dari kamar kosong. Pengelola memilih berdasarkan '
                    'siapa yang duluan menghubungi atau kesan pribadi.</p></div>', unsafe_allow_html=True)
    with m2:
        st.markdown('<div class="kartu"><div class="ikon">💸</div><h4>Keterlambatan pembayaran sewa</h4>'
                    '<p>Sebagian penghuni membayar melewati jatuh tempo, dan pengelola baru tahu setelah '
                    'keterlambatan terjadi sehingga arus kas terganggu.</p></div>', unsafe_allow_html=True)

    st.write("")
    st.subheader("Solusi: tiga algoritma")
    a1, a2, a3 = st.columns(3)
    for kol, ikon, judul, isi in (
        (a1, "🏆", "SAW", "Merangking calon penghuni dari 5 kriteria berbobot dan menentukan siapa yang diterima."),
        (a2, "🎲", "Naive Bayes", "Menghitung peluang penghuni membayar Tepat Waktu atau Terlambat dari data historis."),
        (a3, "🌳", "C4.5", "Membangun pohon keputusan dan aturan IF-THEN yang mudah dipahami pengelola."),
    ):
        kol.markdown(f'<div class="kartu"><div class="ikon">{ikon}</div><h4>{judul}</h4><p>{isi}</p></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.caption("Catatan: data yang digunakan adalah data dummy yang disusun mendekati kondisi nyata di mitra.")


def halaman_saw():
    df_calon = st.session_state["calon"]
    hero("Seleksi Calon Penghuni", "Metode Simple Additive Weighting (SAW)", tag="Algoritma 1 · SAW")
    kriteria = [c for c in df_calon.columns if c not in ("Kode", "Nama")]
    default_bobot = [30, 25, 20, 10, 15]
    default_jenis = ["Benefit", "Benefit", "Benefit", "Cost", "Benefit"]

    with st.container(border=True):
        langkah("Langkah 1")
        st.markdown("#### Atur kriteria dan bobot")
        bobot, jenis = {}, {}
        cols = st.columns(len(kriteria))
        for i, k in enumerate(kriteria):
            with cols[i]:
                st.markdown(f"**C{i+1}** · {k}")
                bobot[k] = st.number_input("Bobot (%)", 0, 100, default_bobot[i % 5], key=f"w{i}")
                jenis[k] = st.selectbox("Jenis", ["Benefit", "Cost"],
                                        index=0 if default_jenis[i % 5] == "Benefit" else 1, key=f"j{i}")
        total = sum(bobot.values())
        if total == 0:
            st.error("Total bobot tidak boleh 0.")
            st.stop()
        if total != 100:
            st.warning(f"Total bobot {total}%. Bobot akan dinormalisasi otomatis.")
        else:
            st.caption("✅ Total bobot 100%.")

    R, V, w, hasil = hitung_saw(df_calon, kriteria, bobot, jenis)

    with st.container(border=True):
        langkah("Hasil")
        kiri, kanan = st.columns([1, 2.2])
        kamar = kiri.number_input("Jumlah kamar kosong", 1, len(hasil), min(3, len(hasil)))
        hasil["Keputusan"] = ["Diterima" if r <= kamar else "Cadangan" for r in hasil["Ranking"]]
        terbaik = hasil.iloc[0]
        with kiri:
            kotak_hasil("Calon penghuni terbaik", terbaik["Nama"],
                        f"{terbaik['Kode']} · V = {terbaik['Nilai Preferensi (V)']:.4f}")
            st.caption(f"{kamar} calon teratas berstatus **Diterima**, sisanya **Cadangan**.")
        data_g = hasil.rename(columns={"Nilai Preferensi (V)": "V"})
        dasar = alt.Chart(data_g).encode(
            x=alt.X("V:Q", scale=alt.Scale(domain=[0, 1]), title="Nilai preferensi (V)"),
            y=alt.Y("Nama:N", sort=list(data_g["Nama"]), title=None))
        batang = dasar.mark_bar(cornerRadiusEnd=6).encode(
            color=alt.Color("Keputusan:N", scale=alt.Scale(domain=["Diterima", "Cadangan"],
                                                           range=[WARNA["Diterima"], WARNA["Cadangan"]]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Ranking", "Kode", "Nama", "V", "Keputusan"])
        teks = dasar.mark_text(align="left", dx=4, color="#334155").encode(text=alt.Text("V:Q", format=".3f"))
        kanan.altair_chart((batang + teks).properties(height=310), use_container_width=True)
        st.dataframe(warnai(hasil, ["Keputusan"]), hide_index=True, width="stretch",
                     column_config={"Nilai Preferensi (V)": st.column_config.ProgressColumn(
                         "Nilai Preferensi (V)", min_value=0, max_value=1, format="%.4f")})

    st.markdown("#### Langkah perhitungan")
    t1, t2, t3 = st.tabs(["📋 Matriks keputusan (X)", "📐 Normalisasi (R)", "⚖️ Terbobot (W × R)"])
    with t1:
        st.dataframe(df_calon, hide_index=True, width="stretch")
    with t2:
        st.latex(r"r_{ij}=\frac{x_{ij}}{\max x_j}\ \text{(benefit)}\qquad r_{ij}=\frac{\min x_j}{x_{ij}}\ \text{(cost)}")
        st.dataframe(pd.concat([df_calon[["Kode"]], R], axis=1), hide_index=True, width="stretch")
    with t3:
        st.latex(r"V_i=\sum_{j} w_j \, r_{ij}")
        st.caption("Bobot ternormalisasi: " + ", ".join(f"C{i+1} = {w[k]:.2f}" for i, k in enumerate(kriteria)))
        st.dataframe(pd.concat([df_calon[["Kode"]], V], axis=1), hide_index=True, width="stretch")


def halaman_nb():
    df = st.session_state["penghuni"]
    hero("Prediksi Status Pembayaran", "Algoritma Naive Bayes dengan Laplace smoothing", tag="Algoritma 2 · Naive Bayes")
    kelas, prior, likelihood = latih_nb(df)
    tab1, tab2, tab3 = st.tabs(["🔮 Prediksi penghuni", "📊 Model (prior & likelihood)", "✅ Evaluasi akurasi"])

    with tab1:
        with st.container(border=True):
            st.markdown("#### Data penghuni")
            masukan = form_penghuni("nb", df)
            tombol = st.button("Prediksi", type="primary", key="btn_nb")
        if tombol:
            hasil, skor, posterior, rincian = prediksi_nb(masukan, kelas, prior, likelihood)
            kiri, kanan = st.columns([1, 1.4])
            with kiri:
                kotak_hasil("Hasil prediksi", hasil, f"Peluang {posterior[hasil]:.1%}", hasil == "Tepat Waktu")
                if hasil == "Terlambat":
                    st.info("Saran: kirim pengingat pembayaran lebih awal atau minta deposit.")
            with kanan:
                pdat = pd.DataFrame({"Kelas": list(posterior), "Peluang": list(posterior.values())})
                kanan.altair_chart(alt.Chart(pdat).mark_bar(cornerRadiusEnd=6).encode(
                    x=alt.X("Peluang:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("Kelas:N", title=None),
                    color=alt.Color("Kelas:N", scale=alt.Scale(domain=list(WARNA)[:2], range=list(WARNA.values())[:2]),
                                    legend=None)).properties(height=140), use_container_width=True)
            st.markdown("#### Langkah perhitungan")
            cols = st.columns(len(kelas))
            for i, c in enumerate(kelas):
                with cols[i].container(border=True):
                    st.markdown(f"**Kelas {c}**")
                    st.dataframe(pd.DataFrame(rincian[c], columns=["Komponen", "Nilai"]).style.format({"Nilai": "{:.4f}"}),
                                 hide_index=True, width="stretch")
                    st.markdown(f"Hasil kali = **{skor[c]:.6f}** → {posterior[c]:.2%}")

    with tab2:
        st.markdown("#### Probabilitas prior")
        st.dataframe(pd.DataFrame({"Kelas": kelas, "Jumlah": [(df[LABEL] == c).sum() for c in kelas],
                                   "P(C)": [round(prior[c], 4) for c in kelas]}), hide_index=True)
        st.markdown("#### Likelihood P(atribut | kelas)")
        st.caption("Laplace smoothing: (n_xc + 1) / (n_c + k), k = banyak nilai unik atribut.")
        cols = st.columns(2)
        for i, f in enumerate(FITUR_NB):
            with cols[i % 2]:
                st.markdown(f"**{f}**")
                st.dataframe(pd.DataFrame(likelihood[f]).round(4), width="stretch")

    with tab3:
        tampil_evaluasi("nb", df, lambda r, s: evaluasi_nb(df, r, s))


def tampil_evaluasi(prefix, df, fungsi):
    c1, c2 = st.columns(2)
    rasio = c1.slider("Porsi data uji", 0.1, 0.5, 0.2, 0.05, key=f"{prefix}_rasio")
    seed = c2.number_input("Random seed", 0, 9999, 2, key=f"{prefix}_seed")
    n_latih, uji, akurasi, cm = fungsi(rasio, int(seed))
    m1, m2, m3 = st.columns(3)
    angka(m1, "Akurasi", f"{akurasi:.1%}")
    angka(m2, "Data latih", n_latih)
    angka(m3, "Data uji", len(uji))
    st.write("")
    kiri, kanan = st.columns([1, 1.6])
    with kiri:
        st.markdown("**Confusion matrix**")
        st.altair_chart(grafik_cm(cm), use_container_width=True)
    with kanan:
        st.markdown("**Detail data uji**")
        st.dataframe(warnai(uji, [LABEL, "Prediksi"]), hide_index=True, width="stretch", height=260)


def halaman_c45():
    df = st.session_state["penghuni"]
    hero("Pohon Keputusan Status Pembayaran", "Algoritma C4.5: entropy, gain, split info, dan gain ratio",
         tag="Algoritma 3 · C4.5")
    with st.expander("⚙️ Pengaturan pohon", expanded=False):
        p1, p2, p3 = st.columns(3)
        kriteria = p1.selectbox("Pemilihan atribut", ["Gain Ratio", "Gain"],
                                help="C4.5 asli memakai Gain Ratio; sebagian materi memakai Gain tertinggi.")
        max_depth = p2.slider("Kedalaman maksimum", 1, 5, 3)
        min_sampel = p3.slider("Minimal data untuk dipecah", 2, 15, 4)
    pohon, log = pohon_cache(df, kriteria, max_depth, min_sampel)
    aturan = aturan_c45(pohon)

    tab1, tab2, tab3, tab4 = st.tabs(["🌳 Pohon & aturan", "🧮 Perhitungan node", "🔮 Prediksi penghuni",
                                      "✅ Evaluasi & perbandingan"])
    with tab1:
        m1, m2, m3 = st.columns(3)
        angka(m1, "Atribut akar", pohon.get("atribut", "-"))
        angka(m2, "Jumlah node keputusan", len(log))
        angka(m3, "Jumlah aturan", len(aturan))
        st.write("")
        with st.container(border=True):
            st.graphviz_chart(dot_c45(pohon), use_container_width=True)
        st.markdown("#### Aturan IF-THEN")
        st.dataframe(warnai(aturan, ["THEN"]), hide_index=True, width="stretch",
                     column_config={"Keyakinan": st.column_config.ProgressColumn(
                         "Keyakinan", min_value=0, max_value=1, format="percent")})

    with tab2:
        st.latex(r"Entropy(S)=-\sum p_i \log_2 p_i \qquad Gain(S,A)=Entropy(S)-\sum \frac{|S_v|}{|S|}Entropy(S_v)")
        st.latex(r"SplitInfo(S,A)=-\sum \frac{|S_v|}{|S|}\log_2\frac{|S_v|}{|S|} \qquad GainRatio=\frac{Gain(S,A)}{SplitInfo(S,A)}")
        if not log:
            st.info("Pohon hanya terdiri dari satu daun.")
        for item in log:
            jalur = " AND ".join(f"{a} = {v}" for a, v in item["jalur"]) or "Semua data (akar)"
            with st.expander(f"Node {item['id']} · {jalur} · {item['n']} data → pilih **{item['terpilih']}**",
                             expanded=item["id"] == 1):
                st.caption(f"Entropy total = {item['entropy']:.4f}")
                tabel = tabel_tampil(item["tabel"])
                st.dataframe(
                    tabel.style.apply(
                        lambda r: ["background-color:#EEF2FF; font-weight:600" if r["Atribut"] == item["terpilih"]
                                   and r["Nilai"] == "" else "" for _ in r], axis=1),
                    hide_index=True, width="stretch")

    with tab3:
        with st.container(border=True):
            st.markdown("#### Data penghuni")
            masukan = form_penghuni("c45", df)
            tombol = st.button("Prediksi", type="primary", key="btn_c45")
        if tombol:
            hasil, jalur, daun = prediksi_c45(pohon, masukan)
            yakin = daun["dist"].get(hasil, 0) / daun["n"]
            kiri, kanan = st.columns([1, 1.4])
            with kiri:
                kotak_hasil("Hasil prediksi", hasil, f"Keyakinan daun {yakin:.0%} ({daun['n']} data)",
                            hasil == "Tepat Waktu")
            with kanan:
                st.markdown("**Jalur keputusan**")
                for i, (a, v) in enumerate(jalur, 1):
                    st.markdown(f"{i}. **{a}** = {v}")
                st.markdown(f"→ **{hasil}**")

    with tab4:
        st.caption("Pembagian data latih/uji sama dengan Naive Bayes sehingga akurasinya bisa dibandingkan.")
        tampil_evaluasi("c45", df, lambda r, s: evaluasi_c45(df, r, s, kriteria, max_depth, min_sampel))
        st.markdown("#### Perbandingan dengan Naive Bayes (30 kali pembagian data)")
        rasio = st.session_state.get("c45_rasio", 0.2)
        banding = banding_model(df, rasio, kriteria, max_depth, min_sampel)
        b1, b2 = st.columns(2)
        angka(b1, "Rata-rata akurasi Naive Bayes", f"{banding['Naive Bayes'].mean():.1%}")
        angka(b2, "Rata-rata akurasi C4.5", f"{banding['C4.5'].mean():.1%}")
        panjang = banding.melt(id_vars="Seed", var_name="Model", value_name="Akurasi")
        st.altair_chart(alt.Chart(panjang).mark_line(point=True).encode(
            x="Seed:O", y=alt.Y("Akurasi:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Model:N", scale=alt.Scale(range=["#4F46E5", "#0EA5E9"]))).properties(height=260),
            use_container_width=True)


def halaman_data():
    hero("Kelola Data", "Tambah, ubah, atau hapus data. Unduh CSV untuk menyimpan permanen.", tag="Data")
    t1, t2 = st.tabs(["🧑‍🎓 Calon penghuni (SAW)", "🏠 Data historis penghuni (Naive Bayes & C4.5)"])
    for tab, key, nama in ((t1, "calon", "data_calon_penghuni.csv"), (t2, "penghuni", "data_penghuni.csv")):
        with tab:
            baru = st.data_editor(st.session_state[key], num_rows="dynamic", hide_index=True, width="stretch",
                                  key=f"ed_{key}")
            a, b, _ = st.columns([1, 1, 3])
            if a.button("💾 Simpan perubahan", key=f"s_{key}", type="primary"):
                st.session_state[key] = baru.dropna().reset_index(drop=True)
                st.success("Data diperbarui.")
            b.download_button("⬇️ Unduh CSV", baru.to_csv(index=False), nama, "text/csv", key=f"d_{key}")
    st.divider()
    if st.button("↺ Reset ke data awal"):
        for k in ("calon", "penghuni"):
            st.session_state.pop(k, None)
        st.rerun()


# ================================================================ MAIN
def main():
    st.set_page_config(page_title="SPK Maverick Kost", page_icon="🏠", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    ambil_data("calon", "data_calon_penghuni.csv")
    ambil_data("penghuni", "data_penghuni.csv")
    nav = st.navigation({
        "Menu": [st.Page(halaman_beranda, title="Beranda", icon=":material/home:", default=True)],
        "Algoritma": [
            st.Page(halaman_saw, title="Seleksi Calon (SAW)", icon=":material/leaderboard:", url_path="saw"),
            st.Page(halaman_nb, title="Prediksi (Naive Bayes)", icon=":material/casino:", url_path="naive-bayes"),
            st.Page(halaman_c45, title="Pohon Keputusan (C4.5)", icon=":material/account_tree:", url_path="c45"),
        ],
        "Data": [st.Page(halaman_data, title="Kelola Data", icon=":material/table_edit:", url_path="data")],
    })
    with st.sidebar:
        st.markdown("**🏠 Maverick Kost**")
        st.caption("SPK pengelolaan penghuni kost dekat Politeknik Negeri Manado.\n\n"
                   "Kelompok 3 · 5 TI 1 · Kecerdasan Buatan 2026")
    nav.run()


if __name__ == "__main__":
    main()
