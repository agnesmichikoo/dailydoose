"""
Daily Doose: prototipe deteksi melamun, seluruhnya dalam Python (Streamlit).

Jalankan:  streamlit run app.py

Alurnya:
1. Pengguna menjawab lima pertanyaan tentang perasaannya (skala 1 sampai 7).
2. Model supervised (Decision Tree) memperkirakan apakah sedang melamun.
3. Model unsupervised (K-Means) menempatkan pengguna ke salah satu kelompok pola.
4. Saran fokus disesuaikan dengan jawaban.
5. Pengguna menjawab kenyataan. Jawaban disimpan ke data/jawaban.csv.
Game kecil hanya hiburan dan tidak masuk ke perkiraan.
"""

import random
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
FILE_JAWABAN = BASE / "data" / "jawaban.csv"
XP_PER_JAWABAN = 10
DURASI_TITIK = 15

CERITA = {
    "esm07": "Bayangkan kamu sedang membaca materi kuliah. Seberapa fokus pikiranmu pada bacaan itu sekarang?",
    "esm10": "Coba perhatikan isi kepalamu sebentar. Seberapa jernih dan teratur pikiranmu saat ini?",
    "esm16": "Kalau kamu melihat ke dalam perasaanmu sekarang, seberapa bahagia kamu merasa?",
    "esm20": "Ada sesuatu yang mengganjal atau membuatmu khawatir? Seberapa cemas kamu merasa sekarang?",
    "esm21": "Setelah hari yang panjang, seberapa lelah tubuh dan pikiranmu saat ini?",
}

WARNA = {
    "esm07": "#4cc9f0",
    "esm10": "#4361ee",
    "esm16": "#f9c74f",
    "esm20": "#f3722c",
    "esm21": "#9b5de5",
}

# (ambang, saran). Ambang 3 berarti nilai <= 3, ambang 5 berarti nilai >= 5.
SARAN = {
    "esm07": (3, "Coba mulai dengan 2 menit. Tulis satu hal yang mau kamu kerjakan, lalu kerjakan hanya itu."),
    "esm10": (3, "Pikiran yang ruwet sering terasa lebih ringan setelah ditulis. Coba catat tiga hal yang ada di kepalamu."),
    "esm16": (3, "Pilih satu hal kecil yang kamu suka hari ini, misalnya minum sesuatu yang hangat sambil jalan sebentar."),
    "esm20": (5, "Coba tarik napas 4 hitungan, tahan 4, lalu hembuskan 6. Ulangi tiga kali."),
    "esm21": (5, "Tubuh yang lelah ikut membuat pikiran melayang. Istirahat 10 menit tanpa layar bisa membantu."),
}

NEGATIF = {"esm20", "esm21"}

LABEL_NILAI = ["", "Rendah sekali", "Rendah", "Agak rendah", "Pertengahan", "Agak tinggi", "Tinggi", "Tinggi sekali"]
PESAN_NILAI = ["", "Tidak apa-apa, jujur saja.", "Oke, kita catat.", "Lumayan ya.", "Pas di tengah.",
               "Ada cukup banyak di sana.", "Wah, banyak sekali!", "Sangat terasa ya."]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Lilita+One&family=Nunito:wght@400;700;900&display=swap');

:root { --mint: #a8e6cf; --mint-tua: #6fcfae; --pink: #ffc8dd; --kuning: #fff1a8; --biru: #c4e4ff; --ink: #2f3a57; --ink-lembut: #6b7594; }
.stApp { background: linear-gradient(170deg, #fff8f1 0%, #fdf1f7 50%, #f0fbf6 100%); color: var(--ink); font-family: 'Nunito', 'Segoe UI', sans-serif; font-size: 1.12rem; }
.stApp p, .stApp label, .stApp span, .stApp div { font-family: 'Nunito', 'Segoe UI', sans-serif; color: var(--ink); }
[data-testid="stCaptionContainer"] p { font-size: 1.15rem !important; color: var(--ink-lembut) !important; font-weight: 700; }

.judul { font-family: 'Lilita One', cursive; font-size: 4.4rem; line-height: .95; letter-spacing: .01em; margin: 0; color: #4f6fb0 !important; text-shadow: 4px 4px 0 var(--pink); animation: turun .6s ease both; }
.sapa { font-size: 1.4rem; font-weight: 700; color: var(--ink-lembut) !important; margin: 10px 0 14px; }
.subjudul { font-family: 'Lilita One', cursive; font-size: 3rem; line-height: 1; color: #4f6fb0 !important; margin: 0 0 8px; text-shadow: 3px 3px 0 var(--pink); }
.kartu { background: #ffffff; border-radius: 32px; padding: 24px 22px; box-shadow: 0 14px 0 #f3e9f1, 0 20px 36px rgba(79,111,176,.10); border: 3px solid #f6eef4; margin: 12px 0 18px; animation: naik-masuk .55s cubic-bezier(.2,.9,.3,1.2) both; }
.cerita { font-family: 'Lilita One', cursive; font-size: 2.1rem; line-height: 1.2; margin: 12px 0 18px; color: var(--ink) !important; letter-spacing: .01em; }
.nilai-label { font-family: 'Lilita One', cursive; text-align: center; font-size: 2.3rem; margin-top: 6px; color: #4f6fb0 !important; animation: pop .35s ease both; }
.pesan { text-align: center; color: var(--ink-lembut) !important; font-size: 1.3rem; font-weight: 800; }
.progres { display: flex; gap: 8px; margin: 6px 0 18px; }
.progres i { flex: 1; height: 16px; border-radius: 99px; background: #eee6ef; transition: background .4s ease; }
.progres i.on { background: linear-gradient(90deg, var(--mint), var(--pink)); animation: isi .5s ease both; }
.lencana { display: inline-block; background: var(--kuning); border-radius: 99px; padding: 8px 18px; font-family: 'Lilita One', cursive; color: #7a5d00 !important; font-size: 1.3rem; margin-top: 4px; box-shadow: 0 4px 0 #f0de7a; }
.tebakan { font-family: 'Lilita One', cursive; font-size: 2.8rem; line-height: 1.1; margin: 4px 0; color: var(--ink) !important; }
.kecil { font-size: 1.22rem; color: var(--ink-lembut) !important; font-weight: 700; line-height: 1.45; }
.tag { display: inline-block; border-radius: 99px; padding: 8px 16px; font-size: 1.2rem; font-weight: 800; margin: 4px; animation: pop .4s ease both; }
.tag-naik { background: var(--mint); color: #15533f !important; }
.tag-turun { background: var(--pink); color: #7a2a48 !important; }
.saran { background: var(--biru); border-radius: 22px; padding: 14px 18px; margin: 10px 0; line-height: 1.5; font-size: 1.22rem; font-weight: 700; animation: naik-masuk .5s ease both; }
.gauge { height: 20px; border-radius: 99px; background: #f1ebf2; overflow: hidden; margin: 10px 0; }
.gauge > div { height: 100%; border-radius: 99px; animation: isi 1s ease both; }

/* karakter */
.orb-bob { display: inline-block; animation: bob 2.4s ease-in-out infinite, pop .45s ease both; }
.orb-bob svg { overflow: visible; }
.mata { transform-box: fill-box; transform-origin: center; animation: kedip 4s infinite; }
.pipi { animation: pipi 2.4s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }
.orb-bob:hover { animation-play-state: paused, paused; }

/* tombol pastel */
.stButton > button { border-radius: 26px; font-family: 'Lilita One', cursive; font-size: 1.6rem; letter-spacing: .02em; padding: 14px 12px; background: #ffffff; color: var(--ink) !important; border: 3px solid #e9e1ec; box-shadow: 0 6px 0 #e9e1ec; transition: transform .12s ease, box-shadow .12s ease; }
.stButton > button p { font-family: 'Lilita One', cursive; font-size: 1.6rem !important; color: var(--ink) !important; }
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 0 #e9e1ec; border-color: #d9cfdc; }
.stButton > button:active { transform: translateY(4px); box-shadow: 0 2px 0 #e9e1ec; }
.stButton > button[kind="primary"] { background: var(--mint); border: 3px solid #8fd9bb; box-shadow: 0 6px 0 #8fd9bb; color: #15533f !important; }
.stButton > button[kind="primary"] p { color: #15533f !important; }
.stButton > button[kind="primary"]:hover { box-shadow: 0 8px 0 #8fd9bb; }
.stButton > button[kind="primary"]:active { box-shadow: 0 2px 0 #8fd9bb; }
.stButton > button:disabled { opacity: .5; transform: none; box-shadow: none; }
.sel-kotak .stButton > button { font-size: 2rem; padding: 6px 0; min-height: 60px; }
[data-testid="stSlider"] { padding-top: 10px; }
[data-testid="stSlider"] [role="slider"] { width: 34px; height: 34px; box-shadow: 0 4px 0 #8fd9bb; border: 3px solid #ffffff; }

@keyframes naik-masuk { from { opacity: 0; transform: translateY(20px) scale(.97); } to { opacity: 1; transform: none; } }
@keyframes turun { from { opacity: 0; transform: translateY(-14px); } to { opacity: 1; transform: none; } }
@keyframes pop { 0% { opacity: 0; transform: scale(.7); } 70% { transform: scale(1.08); } 100% { opacity: 1; transform: scale(1); } }
@keyframes isi { from { width: 0; } }
@keyframes bob { 0%,100% { transform: translateY(0) rotate(-3deg); } 50% { transform: translateY(-10px) rotate(3deg); } }
@keyframes kedip { 0%,90%,100% { transform: scaleY(1); } 93% { transform: scaleY(.08); } }
@keyframes pipi { 0%,100% { opacity: .55; transform: scale(1); } 50% { opacity: .9; transform: scale(1.12); } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


@st.cache_resource
def muat_model():
    melamun = joblib.load(BASE / "models" / "model_melamun.joblib")
    kelompok = joblib.load(BASE / "models" / "model_kelompok.joblib")
    return melamun, kelompok


def perkirakan(melamun, kelompok, nilai):
    """nilai: dict {kolom_esm: angka 1-7}"""
    fitur = melamun["fitur"]
    baris = pd.DataFrame([[nilai[c] for c in fitur]], columns=fitur)
    peluang = melamun["model"].predict_proba(baris.values)[0][1]
    skala_kelompok = kelompok["skala"].transform(baris.values)
    no_kelompok = int(kelompok["kmeans"].predict(skala_kelompok)[0])
    info_kelompok = kelompok["deskripsi"][no_kelompok]
    return float(peluang), no_kelompok, info_kelompok


def simpan_jawaban(nilai, peluang, tebakan, kenyataan):
    FILE_JAWABAN.parent.mkdir(exist_ok=True)
    baris = {
        "waktu": datetime.now().isoformat(timespec="seconds"),
        **nilai,
        "peluang_melamun": round(peluang, 3),
        "tebakan": tebakan,
        "kenyataan": kenyataan,
    }
    pd.DataFrame([baris]).to_csv(FILE_JAWABAN, mode="a", header=not FILE_JAWABAN.exists(), index=False)


def hitung_jawaban():
    if not FILE_JAWABAN.exists():
        return 0
    return len(pd.read_csv(FILE_JAWABAN))


def daftar_saran(nilai):
    kandidat = []
    for kolom, (ambang, teks) in SARAN.items():
        v = nilai[kolom]
        kena = v <= 3 if ambang == 3 else v >= 5
        if kena:
            kandidat.append((abs(v - 4), teks))
    kandidat.sort(key=lambda x: x[0], reverse=True)
    pilih = [t for _, t in kandidat[:3]]
    if not pilih:
        pilih = ["Tidak ada yang menonjol sekarang. Pertahankan ritme yang sudah berjalan."]
    return pilih


def orb_svg(v, warna, ukuran=130, negatif=False):
    """Karakter bulat yang lucu. Mulutnya tersenyum makin lebar saat nilainya naik.
    Untuk perasaan negatif (cemas, lelah), nilai tinggi justru membuat mulutnya murung."""
    e = 8 - v if negatif else v
    r = 42 + (v - 1) * 1.4
    ctrl = 100 + (e - 4) * 8
    svg = (
        f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 150 150" aria-hidden="true">'
        f'<circle cx="75" cy="75" r="{r:.1f}" fill="{warna}"/>'
        f'<circle cx="62" cy="58" r="{r * 0.22:.1f}" fill="#ffffff" opacity=".55"/>'
        '<ellipse class="mata" cx="58" cy="68" rx="5.5" ry="8" fill="#2f3a57"/>'
        '<ellipse class="mata" cx="92" cy="68" rx="5.5" ry="8" fill="#2f3a57"/>'
        '<circle class="pipi" cx="44" cy="84" r="8" fill="#ff9eb8"/>'
        '<circle class="pipi" cx="106" cy="84" r="8" fill="#ff9eb8"/>'
        f'<path d="M 60 88 Q 75 {ctrl:.1f} 90 88" stroke="#2f3a57" stroke-width="4.5" fill="none" stroke-linecap="round"/>'
        "</svg>"
    )
    return f'<div class="orb-bob">{svg}</div>'


def progres_html(aktif, total=7):
    segmen = "".join(f'<i class="{"on" if i < aktif else ""}"></i>' for i in range(total))
    return f'<div class="progres">{segmen}</div>'


def pindah(tahap):
    st.session_state["tahap"] = tahap


def simpan_nilai_lalu(tahap, fitur):
    """Menyimpan nilai slider yang sedang tampil, lalu pindah halaman.
    Slider yang tidak tampil akan dihapus Streamlit, jadi nilainya perlu disimpan dulu."""
    nilai = dict(st.session_state.get("nilai", {f: 4 for f in fitur}))
    for f in fitur:
        if f"v_{f}" in st.session_state:
            nilai[f] = st.session_state[f"v_{f}"]
    st.session_state["nilai"] = nilai
    st.session_state["tahap"] = tahap


def lencana_html():
    jumlah = hitung_jawaban()
    xp = jumlah * XP_PER_JAWABAN
    level = xp // 50 + 1
    return f'<span class="lencana">Level {level} &middot; {xp} XP</span>'


# ---------- halaman ----------

def halaman_awal(fitur):
    st.markdown('<h1 class="judul">Daily Doose</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sapa">Hai. Lima pertanyaan singkat, lalu aku coba menebak.</p>', unsafe_allow_html=True)
    st.markdown(lencana_html(), unsafe_allow_html=True)
    st.markdown(f'<div class="kartu" style="text-align:center">{orb_svg(4, "#ffc9b5")}'
                '<div class="cerita">Siap mulai?</div>'
                '<div class="kecil">Aku hanya melihat lima perasaan. Tidak melihat jam, tempat, atau tugasmu. '
                'Hasilnya bisa meleset, dan itu wajar.</div></div>', unsafe_allow_html=True)
    st.button("Mulai", type="primary", use_container_width=True, on_click=pindah, args=("tanya_0",))
    st.button("Main game kecil", use_container_width=True, on_click=pindah, args=("menu_game",))


def halaman_tanya(i, fitur):
    kolom = fitur[i]
    key = f"v_{kolom}"
    nilai_awal = st.session_state.get("nilai", {}).get(kolom, 4)
    v = st.session_state.get(key, nilai_awal)

    st.markdown(progres_html(i + 1, total=len(fitur)), unsafe_allow_html=True)
    st.markdown(f'<div class="kartu">'
                f'<div style="display:flex;justify-content:center">{orb_svg(v, WARNA[kolom], negatif=kolom in NEGATIF)}</div>'
                f'<div class="cerita">{CERITA[kolom]}</div></div>', unsafe_allow_html=True)
    st.slider("Nilai", min_value=1, max_value=7, value=nilai_awal, key=key, label_visibility="collapsed")
    v = st.session_state.get(key, nilai_awal)
    st.markdown(f'<div class="nilai-label">{v} &middot; {LABEL_NILAI[v]}</div>'
                f'<div class="pesan">{PESAN_NILAI[v]}</div>', unsafe_allow_html=True)

    kiri, kanan = st.columns(2)
    if i > 0:
        kiri.button("Kembali", use_container_width=True, on_click=simpan_nilai_lalu,
                    args=(f"tanya_{i - 1}", fitur))
    if i < len(fitur) - 1:
        kanan.button("Lanjut", type="primary", use_container_width=True, on_click=simpan_nilai_lalu,
                     args=(f"tanya_{i + 1}", fitur))
    else:
        kanan.button("Lihat tebakanku", type="primary", use_container_width=True, on_click=simpan_nilai_lalu,
                     args=("mikir", fitur))


def halaman_mikir(melamun, kelompok, fitur):
    st.markdown(f'<div class="kartu" style="text-align:center">{orb_svg(4, "#bfe3ff")}'
                '<div class="cerita">Sebentar, aku coba tebak...</div></div>', unsafe_allow_html=True)
    nilai = st.session_state["nilai"]
    with st.spinner(""):
        time.sleep(1.0)
    peluang, no_kelompok, info = perkirakan(melamun, kelompok, nilai)
    st.session_state["hasil"] = {"nilai": nilai, "peluang": peluang, "kelompok": no_kelompok, "info": info}
    st.session_state["tersimpan"] = False
    pindah("hasil")
    st.rerun()


def halaman_hasil():
    hasil = st.session_state["hasil"]
    peluang = hasil["peluang"]
    persen = round(peluang * 100)
    melamun = peluang >= 0.5
    warna = "#e0527a" if melamun else "#1f9d7a"
    info = hasil["info"]

    naik = "".join(f'<span class="tag tag-naik">{x}</span>' for x in info["naik"])
    turun = "".join(f'<span class="tag tag-turun">{x}</span>' for x in info["turun"])
    st.markdown(
        f'<div class="kartu">'
        f'<div class="kecil">Peluang sedang melamun</div>'
        f'<div class="tebakan">{persen}%</div>'
        f'<div class="gauge"><div style="width:{persen}%;background:{warna}"></div></div>'
        f'<div class="tebakan" style="font-size:1.25rem">{"Kayaknya kamu melamun" if melamun else "Kayaknya kamu fokus"}</div>'
        f'<div class="kecil">Pola kamu mirip kelompok {hasil["kelompok"]} ({info["jumlah_orang"]} orang dalam data).</div>'
        f'<div class="kecil" style="margin-top:10px">Cenderung lebih tinggi pada</div><div>{naik}</div>'
        f'<div class="kecil" style="margin-top:8px">Cenderung lebih rendah pada</div><div>{turun}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="kartu"><div class="tebakan" style="font-size:1.1rem">Saran kecil untuk kamu</div>'
                + "".join(f'<div class="saran">{s}</div>' for s in daftar_saran(hasil["nilai"]))
                + '<div class="kecil">Ini saran umum, bukan pengganti bantuan profesional. Kalau perasaan ini terus '
                  'berlangsung, bicara dengan layanan konseling kampus.</div></div>', unsafe_allow_html=True)

    if not st.session_state.get("tersimpan"):
        st.markdown('<div class="kartu"><div class="tebakan" style="font-size:1.15rem">Tadi kamu sebenarnya lagi apa?</div>'
                    '<div class="kecil">Jujur saja, tidak ada yang salah.</div></div>', unsafe_allow_html=True)
        kiri, kanan = st.columns(2)
        kiri.button("Melamun", type="primary", use_container_width=True,
                    on_click=simpan_dan_xp, args=("melamun",))
        kanan.button("Tidak melamun", use_container_width=True,
                     on_click=simpan_dan_xp, args=("tidak melamun",))
    else:
        st.success("Makasih! Jawabanmu sudah tersimpan.")
        kiri, kanan = st.columns(2)
        kiri.button("Cek lagi", type="primary", use_container_width=True, on_click=ulang)
        kanan.button("Main game kecil", use_container_width=True, on_click=pindah, args=("menu_game",))


def simpan_dan_xp(kenyataan):
    hasil = st.session_state["hasil"]
    peluang = hasil["peluang"]
    tebakan = "melamun" if peluang >= 0.5 else "tidak melamun"
    simpan_jawaban(hasil["nilai"], peluang, tebakan, kenyataan)
    st.session_state["tersimpan"] = True
    st.toast(f"Makasih! +{XP_PER_JAWABAN} XP")


def ulang():
    for f in list(st.session_state.keys()):
        if f.startswith("v_"):
            del st.session_state[f]
    st.session_state.pop("hasil", None)
    st.session_state.pop("nilai", None)
    st.session_state["tersimpan"] = False
    pindah("awal")


def halaman_menu():
    st.markdown('<h1 class="subjudul">Pilih game kecil</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sapa">Hanya hiburan. Skornya tidak disimpan dan tidak masuk ke tebakan.</p>',
                unsafe_allow_html=True)
    st.button("Tekan titik: 15 detik", use_container_width=True, on_click=pindah, args=("game_titik",))
    st.button("Cari yang beda: 5 ronde", use_container_width=True, on_click=pindah, args=("game_beda",))
    st.button("Ingat urutan warna", use_container_width=True, on_click=pindah, args=("game_urutan",))
    st.button("Kembali", use_container_width=True, on_click=pindah, args=("awal",))


def halaman_titik():
    st.markdown('<h2 class="subjudul">Tekan titiknya</h2>', unsafe_allow_html=True)
    st.session_state.setdefault("titik", {"aktif": False, "mulai": 0.0, "kena": 0, "tampil": 0, "pos": 4})
    s = st.session_state["titik"]

    def mulai():
        s.update({"aktif": True, "mulai": time.time(), "kena": 0, "tampil": 1, "pos": random.randrange(9)})

    def kena():
        s["kena"] += 1
        s["tampil"] += 1
        s["pos"] = random.randrange(9)

    @st.fragment(run_every=0.9)
    def papan():
        if s["aktif"] and time.time() - s["mulai"] >= DURASI_TITIK:
            s["aktif"] = False
        if s["aktif"]:
            st.caption(f"Kena {s['kena']} dari {s['tampil']} titik")
            _pindah_titik_jika_perlu()
        else:
            st.caption("Tekan Mulai, lalu tekan titik yang muncul selama 15 detik.")
        for baris in range(3):
            kolom = st.columns(3)
            for c in range(3):
                idx = baris * 3 + c
                label = "●" if (s["aktif"] and idx == s["pos"]) else " "
                kolom[c].button(label, key=f"titik_{idx}", use_container_width=True,
                                on_click=kena if (s["aktif"] and idx == s["pos"]) else None,
                                disabled=not s["aktif"])

    def _pindah_titik_jika_perlu():
        # titik yang tidak disentuh dalam satu putaran berpindah sendiri
        if time.time() - s.get("terakhir", 0) >= 0.9:
            s["pos"] = random.randrange(9)
            s["tampil"] += 1
            s["terakhir"] = time.time()

    st.button("Mulai", type="primary", use_container_width=True, on_click=mulai, disabled=s["aktif"])
    papan()
    st.button("Kembali ke menu", use_container_width=True, on_click=pindah, args=("menu_game",))


def halaman_beda():
    st.markdown('<h2 class="subjudul">Cari yang beda</h2>', unsafe_allow_html=True)
    pasangan = [("🟦", "🟩"), ("🟧", "🟨"), ("🟪", "🟦"), ("🟥", "🟧"), ("🟩", "🟢")]
    st.session_state.setdefault("beda", {"aktif": False})
    s = st.session_state["beda"]

    def mulai():
        s.update({"aktif": True, "ronde": 0, "benar": 0, "waktu": [], "mulai": time.time()})
        acak_ronde()

    def acak_ronde():
        r = s["ronde"]
        n = 3 if r < 2 else 4 if r < 4 else 5
        biasa, beda = pasangan[min(r, len(pasangan) - 1)]
        s["n"] = n
        s["posisi"] = random.randrange(n * n)
        s["biasa"], s["beda"] = biasa, beda
        s["mulai"] = time.time()

    def pilih(idx):
        s["waktu"].append(time.time() - s["mulai"])
        if idx == s["posisi"]:
            s["benar"] += 1
        s["ronde"] += 1
        if s["ronde"] >= 5:
            s["aktif"] = False
        else:
            acak_ronde()

    if not s["aktif"] and s.get("ronde", 0) >= 5:
        rata = sum(s["waktu"]) / len(s["waktu"])
        st.markdown(f'<div class="kartu"><div class="tebakan" style="font-size:1.2rem">Selesai</div>'
                    f'<div class="kecil">Benar {s["benar"]} dari 5, rata-rata {rata:.1f} detik per ronde.</div></div>',
                    unsafe_allow_html=True)
    elif s["aktif"]:
        st.caption(f"Ronde {s['ronde'] + 1} dari 5. Cari kotak yang berbeda.")
        n = s["n"]
        for baris in range(n):
            kolom = st.columns(n)
            for c in range(n):
                idx = baris * n + c
                isi = s["beda"] if idx == s["posisi"] else s["biasa"]
                kolom[c].button(isi, key=f"beda_{s['ronde']}_{idx}", use_container_width=True,
                                on_click=pilih, args=(idx,))
    else:
        st.caption("Ada lima ronde. Makin lama, warnanya makin mirip.")

    st.button("Mulai" if not s["aktif"] else "Mulai ulang", type="primary", use_container_width=True,
              on_click=mulai)
    st.button("Kembali ke menu", use_container_width=True, on_click=pindah, args=("menu_game",))


def halaman_urutan():
    st.markdown('<h2 class="subjudul">Ingat urutan warna</h2>', unsafe_allow_html=True)
    warna = ["🟥", "🟦", "🟩", "🟨"]
    st.session_state.setdefault("urut", {"seq": [], "input": [], "tahap": "awal", "terbaik": 0})
    s = st.session_state["urut"]

    def mulai():
        s.update({"seq": [random.randrange(4)], "input": [], "tahap": "hafal"})

    def tekan(i):
        s["input"].append(i)
        k = len(s["input"]) - 1
        if s["input"][k] != s["seq"][k]:
            s["tahap"] = "gagal"
            s["terbaik"] = max(s["terbaik"], len(s["seq"]) - 1)
            return
        if len(s["input"]) == len(s["seq"]):
            s["seq"].append(random.randrange(4))
            s["input"] = []
            s["tahap"] = "hafal"

    def ulang_ronde():
        s["input"] = []
        s["tahap"] = "hafal"

    if s["tahap"] == "awal":
        st.caption("Perhatikan urutan warna, lalu ulangi dengan mengetuknya.")
    elif s["tahap"] == "hafal":
        st.markdown(f'<div class="kartu" style="text-align:center;font-size:2rem">{" ".join(warna[x] for x in s["seq"])}</div>',
                    unsafe_allow_html=True)
        st.caption(f"Panjang {len(s['seq'])}. Hafalkan, lalu tekan Sekarang giliranku.")
        st.button("Sekarang giliranku", type="primary", use_container_width=True,
                  on_click=lambda: s.update({"tahap": "ulang"}))
    elif s["tahap"] == "ulang":
        st.caption(f"Ulangi urutannya. Sudah {len(s['input'])} dari {len(s['seq'])}.")
        kolom = st.columns(4)
        for i in range(4):
            kolom[i].button(warna[i], key=f"urut_{len(s['seq'])}_{len(s['input'])}_{i}",
                            use_container_width=True, on_click=tekan, args=(i,))
    else:
        st.markdown(f'<div class="kartu"><div class="tebakan" style="font-size:1.2rem">Hampir!</div>'
                    f'<div class="kecil">Panjang terbaikmu {s["terbaik"]}.</div></div>', unsafe_allow_html=True)

    if s["tahap"] in ("awal", "gagal"):
        st.button("Mulai", type="primary", use_container_width=True, on_click=mulai)
    st.button("Kembali ke menu", use_container_width=True, on_click=pindah, args=("menu_game",))


# ---------- kerangka ----------

st.set_page_config(page_title="Daily Doose", page_icon="🧠", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

melamun, kelompok = muat_model()
fitur = melamun["fitur"]
st.session_state.setdefault("tahap", "awal")
tahap = st.session_state["tahap"]

if tahap == "awal":
    halaman_awal(fitur)
elif tahap.startswith("tanya_"):
    halaman_tanya(int(tahap.split("_")[1]), fitur)
elif tahap == "mikir":
    halaman_mikir(melamun, kelompok, fitur)
elif tahap == "hasil":
    halaman_hasil()
elif tahap == "menu_game":
    halaman_menu()
elif tahap == "game_titik":
    halaman_titik()
elif tahap == "game_beda":
    halaman_beda()
elif tahap == "game_urutan":
    halaman_urutan()
