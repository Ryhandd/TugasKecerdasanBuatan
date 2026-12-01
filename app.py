"""
Sistem Pendukung Keputusan Maverick Kost
Mitra : Maverick Kost (dekat Politeknik Negeri Manado)
Algoritma :
  1. SAW (Simple Additive Weighting)  -> seleksi / ranking calon penghuni
  2. Naive Bayes (kategorikal)        -> prediksi status pembayaran penghuni
"""
from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"
LABEL = "Status Pembayaran"
FITUR_NB = ["Status", "Sumber Dana", "Tipe Kamar", "Lama Tinggal", "Asal Daerah"]

st.set_page_config(page_title="SPK Maverick Kost", page_icon="🏠", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data
def load_csv(nama: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / nama)


def ambil_data(key: str, nama_file: str) -> pd.DataFrame:
    if key not in st.session_state:
        st.session_state[key] = load_csv(nama_file).copy()
    return st.session_state[key]


# ---------------------------------------------------------------- SAW
def hitung_saw(df: pd.DataFrame, kriteria: list, bobot: dict, jenis: dict):
    X = df[kriteria].astype(float)
    R = pd.DataFrame(index=X.index)
    for k in kriteria:
        if jenis[k] == "Benefit":
            R[k] = X[k] / X[k].max()
        else:  # Cost
            R[k] = X[k].min() / X[k]
    total_bobot = sum(bobot.values())
    w = {k: bobot[k] / total_bobot for k in kriteria}
    V = R.mul(pd.Series(w))
    hasil = df[["Kode", "Nama"]].copy()
    hasil["Nilai Preferensi (V)"] = V.sum(axis=1).round(4)
    hasil = hasil.sort_values("Nilai Preferensi (V)", ascending=False).reset_index(drop=True)
    hasil.insert(0, "Ranking", range(1, len(hasil) + 1))
    return R.round(4), V.round(4), w, hasil


# ---------------------------------------------------------------- Naive Bayes
def latih_nb(df: pd.DataFrame):
    """Mengembalikan prior P(C) dan likelihood P(x|C) dengan Laplace smoothing."""
    kelas = sorted(df[LABEL].unique())
    n = len(df)
    prior = {c: (df[LABEL] == c).sum() / n for c in kelas}
    likelihood = {}
    for f in FITUR_NB:
        nilai_unik = sorted(df[f].unique())
        tabel = {}
        for c in kelas:
            sub = df[df[LABEL] == c]
            tabel[c] = {
                v: ((sub[f] == v).sum() + 1) / (len(sub) + len(nilai_unik))
                for v in nilai_unik
            }
        likelihood[f] = tabel
    return kelas, prior, likelihood


def prediksi_nb(data: dict, kelas, prior, likelihood):
    skor = {}
    rincian = {}
    for c in kelas:
        p = prior[c]
        langkah = [f"P({c}) = {prior[c]:.4f}"]
        for f in FITUR_NB:
            # nilai yang tidak ada di data latih -> pakai smoothing minimal
            tabel = likelihood[f][c]
            pv = tabel.get(data[f], 1 / (sum(1 for _ in tabel) + 1))
            p *= pv
            langkah.append(f"P({f}={data[f]} | {c}) = {pv:.4f}")
        skor[c] = p
        rincian[c] = langkah
    total = sum(skor.values())
    posterior = {c: skor[c] / total for c in kelas}
    return max(skor, key=skor.get), skor, posterior, rincian


def evaluasi_nb(df: pd.DataFrame, rasio_uji: float, seed: int):
    uji = df.sample(frac=rasio_uji, random_state=seed)
    latih = df.drop(uji.index)
    kelas, prior, lk = latih_nb(latih)
    pred = [prediksi_nb(r[FITUR_NB].to_dict(), kelas, prior, lk)[0] for _, r in uji.iterrows()]
    uji = uji.assign(Prediksi=pred)
    akurasi = (uji["Prediksi"] == uji[LABEL]).mean()
    cm = pd.crosstab(uji[LABEL], uji["Prediksi"], rownames=["Aktual"], colnames=["Prediksi"])
    return len(latih), uji, akurasi, cm


# ---------------------------------------------------------------- UI
st.sidebar.title("🏠 Maverick Kost")
st.sidebar.caption("SPK Pengelolaan Penghuni Kost\n\nDekat Politeknik Negeri Manado")
menu = st.sidebar.radio(
    "Menu",
    ["Beranda", "Seleksi Calon Penghuni (SAW)", "Prediksi Pembayaran (Naive Bayes)", "Kelola Data"],
)

df_calon = ambil_data("calon", "data_calon_penghuni.csv")
df_penghuni = ambil_data("penghuni", "data_penghuni.csv")

if menu == "Beranda":
    st.title("Sistem Pendukung Keputusan Maverick Kost")
    st.write(
        "Maverick Kost adalah kost yang berada di sekitar **Politeknik Negeri Manado** "
        "dengan penghuni mayoritas mahasiswa. Dari pemantauan di mitra, pemilik kost "
        "menghadapi dua masalah utama:"
    )
    st.markdown(
        """
1. **Memilih calon penghuni** ketika peminat lebih banyak daripada kamar kosong, yang selama ini
   dilakukan secara subjektif.
2. **Keterlambatan pembayaran sewa** dari sebagian penghuni, sehingga arus kas kost terganggu.
"""
    )
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. SAW")
        st.write(
            "Merangking calon penghuni berdasarkan kriteria: kemampuan bayar, rencana lama sewa, "
            "riwayat sewa, jumlah penghuni kamar, dan kelengkapan dokumen."
        )
        st.metric("Calon penghuni", len(df_calon))
    with c2:
        st.subheader("2. Naive Bayes")
        st.write(
            "Memprediksi apakah seorang penghuni cenderung **Tepat Waktu** atau **Terlambat** "
            "membayar, berdasarkan data historis penghuni."
        )
        st.metric("Data historis penghuni", len(df_penghuni))
    st.info("Catatan: data yang digunakan adalah data dummy yang dibuat mendekati kondisi nyata di mitra.")

elif menu == "Seleksi Calon Penghuni (SAW)":
    st.title("Seleksi Calon Penghuni — Metode SAW")
    kriteria = [c for c in df_calon.columns if c not in ("Kode", "Nama")]

    st.subheader("1. Kriteria dan Bobot")
    default_bobot = [30, 25, 20, 10, 15]
    default_jenis = ["Benefit", "Benefit", "Benefit", "Cost", "Benefit"]
    bobot, jenis = {}, {}
    cols = st.columns(len(kriteria))
    for i, k in enumerate(kriteria):
        with cols[i]:
            st.markdown(f"**C{i+1}**  \n{k}")
            bobot[k] = st.number_input("Bobot (%)", 0, 100, default_bobot[i % 5], key=f"w{i}")
            jenis[k] = st.selectbox(
                "Jenis", ["Benefit", "Cost"],
                index=0 if default_jenis[i % 5] == "Benefit" else 1, key=f"j{i}",
            )
    if sum(bobot.values()) == 0:
        st.error("Total bobot tidak boleh 0.")
        st.stop()
    if sum(bobot.values()) != 100:
        st.warning(f"Total bobot = {sum(bobot.values())}%. Bobot akan dinormalisasi otomatis.")

    R, V, w, hasil = hitung_saw(df_calon, kriteria, bobot, jenis)

    st.subheader("2. Matriks Keputusan (X)")
    st.dataframe(df_calon, hide_index=True, width="stretch")

    st.subheader("3. Normalisasi (R)")
    st.latex(r"r_{ij}=\frac{x_{ij}}{\max x_j}\ \text{(benefit)}\qquad r_{ij}=\frac{\min x_j}{x_{ij}}\ \text{(cost)}")
    st.dataframe(pd.concat([df_calon[["Kode"]], R], axis=1), hide_index=True, width="stretch")

    st.subheader("4. Matriks Terbobot (W × R)")
    st.caption("Bobot ternormalisasi: " + ", ".join(f"C{i+1}={w[k]:.2f}" for i, k in enumerate(kriteria)))
    st.latex(r"V_i=\sum_{j} w_j \, r_{ij}")
    st.dataframe(pd.concat([df_calon[["Kode"]], V], axis=1), hide_index=True, width="stretch")

    st.subheader("5. Hasil Perankingan")
    kamar = st.number_input("Jumlah kamar kosong", 1, len(hasil), min(3, len(hasil)))
    hasil["Keputusan"] = ["Diterima" if r <= kamar else "Cadangan" for r in hasil["Ranking"]]
    st.dataframe(hasil, hide_index=True, width="stretch")
    st.bar_chart(hasil.set_index("Nama")["Nilai Preferensi (V)"])
    terbaik = hasil.iloc[0]
    st.success(f"Calon penghuni terbaik: **{terbaik['Nama']}** ({terbaik['Kode']}) dengan V = {terbaik['Nilai Preferensi (V)']}")

elif menu == "Prediksi Pembayaran (Naive Bayes)":
    st.title("Prediksi Status Pembayaran — Naive Bayes")
    kelas, prior, likelihood = latih_nb(df_penghuni)

    tab1, tab2, tab3 = st.tabs(["Prediksi Penghuni Baru", "Model (Prior & Likelihood)", "Evaluasi Akurasi"])

    with tab1:
        st.write("Isi data penghuni untuk memprediksi kecenderungan pembayarannya.")
        cols = st.columns(len(FITUR_NB))
        masukan = {}
        for i, f in enumerate(FITUR_NB):
            with cols[i]:
                masukan[f] = st.selectbox(f, sorted(df_penghuni[f].unique()), key=f"nb{i}")
        if st.button("Prediksi", type="primary"):
            hasil, skor, posterior, rincian = prediksi_nb(masukan, kelas, prior, likelihood)
            if hasil == "Terlambat":
                st.error(f"Prediksi: **{hasil}** (peluang {posterior[hasil]:.1%})")
                st.caption("Saran: terapkan pengingat pembayaran lebih awal atau minta deposit.")
            else:
                st.success(f"Prediksi: **{hasil}** (peluang {posterior[hasil]:.1%})")
            st.subheader("Langkah Perhitungan")
            for c in kelas:
                with st.expander(f"Kelas: {c}", expanded=True):
                    for baris in rincian[c]:
                        st.write("- " + baris)
                    st.write(f"**P(X|{c}) · P({c}) = {skor[c]:.6f}**")
            st.write(
                "Normalisasi posterior: "
                + ", ".join(f"{c} = {posterior[c]:.2%}" for c in kelas)
            )

    with tab2:
        st.subheader("Probabilitas Prior")
        st.dataframe(
            pd.DataFrame({"Kelas": kelas,
                          "Jumlah": [(df_penghuni[LABEL] == c).sum() for c in kelas],
                          "P(C)": [round(prior[c], 4) for c in kelas]}),
            hide_index=True,
        )
        st.subheader("Likelihood P(atribut | kelas)")
        st.caption("Menggunakan Laplace smoothing: (n_xc + 1) / (n_c + k)")
        for f in FITUR_NB:
            st.markdown(f"**{f}**")
            st.dataframe(pd.DataFrame(likelihood[f]).round(4), width="stretch")

    with tab3:
        c1, c2 = st.columns(2)
        rasio = c1.slider("Porsi data uji", 0.1, 0.5, 0.2, 0.05)
        seed = c2.number_input("Random seed", 0, 9999, 2)
        n_latih, uji, akurasi, cm = evaluasi_nb(df_penghuni, rasio, int(seed))
        st.metric("Akurasi", f"{akurasi:.1%}", help=f"{n_latih} data latih, {len(uji)} data uji")
        st.write("Confusion Matrix")
        st.dataframe(cm, width="stretch")
        st.write("Detail data uji")
        st.dataframe(uji, hide_index=True, width="stretch")

else:  # Kelola Data
    st.title("Kelola Data")
    st.caption("Perubahan berlaku selama sesi berjalan. Unduh CSV untuk menyimpan permanen.")
    t1, t2 = st.tabs(["Calon Penghuni (SAW)", "Data Historis Penghuni (Naive Bayes)"])
    with t1:
        baru = st.data_editor(df_calon, num_rows="dynamic", hide_index=True, width="stretch", key="ed_calon")
        if st.button("Simpan perubahan", key="s1"):
            st.session_state["calon"] = baru.dropna().reset_index(drop=True)
            st.success("Data calon penghuni diperbarui.")
        st.download_button("Unduh CSV", baru.to_csv(index=False), "data_calon_penghuni.csv", "text/csv")
    with t2:
        baru2 = st.data_editor(df_penghuni, num_rows="dynamic", hide_index=True, width="stretch", key="ed_penghuni")
        if st.button("Simpan perubahan", key="s2"):
            st.session_state["penghuni"] = baru2.dropna().reset_index(drop=True)
            st.success("Data penghuni diperbarui.")
        st.download_button("Unduh CSV", baru2.to_csv(index=False), "data_penghuni.csv", "text/csv")
    if st.button("Reset ke data awal"):
        for k in ("calon", "penghuni"):
            st.session_state.pop(k, None)
        st.rerun()
