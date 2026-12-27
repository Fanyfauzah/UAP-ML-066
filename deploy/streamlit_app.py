import html, os, sys
import streamlit as st
from lime.lime_text import LimeTextExplainer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('BERT_PATH', 'Fanyyyyy/indobert-sentimen-maxim')

st.set_page_config(page_title='Sentimen Maxim', page_icon='🌸', layout='wide')
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Dancing+Script:wght@700&display=swap');
.stApp,[data-testid="stHeader"]{background:#fff6f9}
[data-testid="stSidebar"]{background:#fdeaf0}
.stApp,.stApp p,.stApp label,[data-testid="stSidebar"] a{color:#5a3342}
.block-container{padding:2.5rem 1.2rem}
textarea,[data-baseweb="select"]>div,[data-baseweb="textarea"]{background:#fff!important;color:#5a3342!important}
.stButton button{background:#e96d94;border:0;width:100%}.stButton button p{color:#fff;font-weight:700}
.card{background:#fff;border:1px solid #f8cddb;border-radius:16px;padding:14px;margin-bottom:12px;box-shadow:0 4px 14px #e96d9418;overflow-x:auto}
.head{background:#fde3ec;border-radius:8px;text-align:center;font-weight:700;font-size:12px;padding:5px;margin-bottom:10px;text-transform:uppercase}
.title{font:700 40px 'Dancing Script',cursive;color:#e96d94}
.kpi{text-align:center}.kpi b{display:block;font-size:24px;color:#e96d94}
.card table{width:100%;border-collapse:collapse;font-size:13px}.card td,.card th{border:0;border-bottom:1px solid #f8cddb;padding:7px 4px;text-align:left}
.bar{background:#fde3ec;border-radius:9px;margin-bottom:8px}.bar i{display:block;height:11px;border-radius:9px;background:#e96d94}
.donut{width:150px;height:150px;border-radius:50%;margin:0 auto 10px;background:radial-gradient(#fff 42%,#0000 43%),conic-gradient(#a9dfcb 0 77.3%,#f49ab6 0 96.4%,#ffcf9f 0)}
.chip{display:inline-block;padding:4px 10px;margin:3px;border-radius:99px}
.nav{background:#fff;border-radius:14px;padding:12px;box-shadow:0 2px 10px #0000001a}
.nav b{display:block;margin-bottom:10px;font-size:17px}
.nav a{display:block;background:#f5f2f4;border-radius:10px;padding:8px 12px;margin-bottom:7px;text-decoration:none!important}
.nav a:hover,.nav a:active{background:#f6cedb}
.stApp:has(#dasbor:target) .nav a[href="#dasbor"],
.stApp:has(#analisis:target) .nav a[href="#analisis"],
.stApp:has(#performa:target) .nav a[href="#performa"],
.stApp:has(#dataset:target) .nav a[href="#dataset"]{background:#e3b7cb;font-weight:700}
</style>""", unsafe_allow_html=True)

def kartu(judul, isi, anchor=''):
    st.markdown(f'<div class="card" id="{anchor}"><div class="head">{judul}</div>{isi}</div>', unsafe_allow_html=True)

def tabel(baris):
    kepala = ''.join(f'<th>{x}</th>' for x in baris[0])
    isi = ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in b) + '</tr>' for b in baris[1:])
    return f'<table><tr>{kepala}</tr>{isi}</table>'

def batang(nama, p):
    return f'{nama} <b>{p:.1%}</b><div class="bar"><i style="width:{p*100:.1f}%"></i></div>'

@st.cache_resource(show_spinner='Memuat model…')
def muat():
    from app import MODEL, NAMA      # memakai model yang sama dengan web Flask
    return MODEL, NAMA

MODEL, NAMA = muat()
st.sidebar.markdown("""<div class="nav"><b>🌷 Navigasi</b>
<a href="#dasbor" target="_self">🏠 Dasbor</a>
<a href="#analisis" target="_self">💬 Analisis Ulasan</a>
<a href="#performa" target="_self">📊 Performa Model</a>
<a href="#dataset" target="_self">🗂️ Dataset</a>
</div>""", unsafe_allow_html=True)

st.markdown('<div class="card" id="dasbor"><div class="title">✿ Sentimen Maxim ✿</div>Dasbor klasifikasi ulasan dengan BiLSTM, IndoBERT, dan LIME</div>', unsafe_allow_html=True)
if 'IndoBERT' not in MODEL:
    st.warning('IndoBERT gagal dimuat. Periksa ID model Hugging Face.')

for kol, (judul, nilai) in zip(st.columns(4), [('🗂️ Total Data', '54.349'), ('✨ Accuracy Terbaik', '91,21%'),
                                              ('🎯 F1 Macro Terbaik', '0,6637'), ('🏆 Model Terpilih', 'IndoBERT')]):
    kol.markdown(f'<div class="card kpi">{judul}<b>{nilai}</b></div>', unsafe_allow_html=True)

kiri, kanan = st.columns([5, 7])
with kiri:
    st.markdown('<div class="head" id="analisis">Tulis Ulasan</div>', unsafe_allow_html=True)
    teks = st.text_area('Ulasan', 'driver nya ramah tapi aplikasinya sering error', max_chars=1000, height=130)
    pilih = st.selectbox('Model', list(MODEL))
    klik = st.button('Analisis 💗')
with kanan:
    if klik and teks.strip():
        fn = MODEL[pilih]
        with st.spinner('Menganalisis…'):
            prob = fn([teks])[0]
            k = int(prob.argmax())
            exp = LimeTextExplainer(class_names=NAMA, random_state=42).explain_instance(
                teks, fn, labels=[k], num_features=8, num_samples=500)
        chip = ''.join(f'<span class="chip" style="background:{"#a9dfcb" if w > 0 else "#f8b4c8"}">{html.escape(t)} {w:.3f}</span>'
                       for t, w in exp.as_list(label=k))
        ikon = ['😞', '😐', '😊'][k]
        kartu('Hasil Prediksi &amp; LIME', f'<h3>{ikon} {NAMA[k]}</h3>' + ''.join(batang(n, float(p)) for n, p in zip(NAMA, prob))
              + '<p>Hijau mendukung, merah muda melawan.</p>' + chip)
    else:
        kartu('Hasil Prediksi &amp; LIME', 'Tulis ulasan lalu klik <b>Analisis</b> 🌷')

a, b = st.columns([7, 5])
with a:
    kartu('Perbandingan Model (Data Uji)', tabel([['Model', 'Accuracy', 'F1 Macro', 'F1 Weighted'],
          ['BiLSTM', '85,69%', '0,6022', '0,8575'], ['IndoBERT 🏆', '91,21%', '0,6637', '0,9125'],
          ['Ensemble', '91,21%', '0,6615', '0,9123']]), 'performa')
with b:
    kartu('F1 IndoBERT per Kelas', batang('Positif', .9643) + batang('Negatif', .8389) + batang('Netral', .1880))

a, b, c = st.columns(3)
with a:
    kartu('Distribusi Data Uji', '<div class="donut"></div>🟢 Positif 77,3%<br>🌸 Negatif 19,1%<br>🟠 Netral 3,6%', 'dataset')
with b:
    kartu('Confusion Matrix IndoBERT', tabel([['Asli \\ Prediksi', 'Neg', 'Net', 'Pos'],
          ['Negatif', 1164, 84, 54], ['Netral', 144, 44, 56], ['Positif', 165, 96, 5005]]))
with c:
    kartu('Alur Dataset', tabel([['Tahap', 'Jumlah'], ['Data mentah', '100.000'], ['Unik &amp; bersih', '45.408'],
          ['Setelah augmentasi', '54.349'], ['Pembagian', '70/15/15']]))
kartu('Catatan Analisis', '🌸 IndoBERT unggul, terutama pada kelas negatif.<br>🌸 Kelas netral masih lemah.<br>🌸 Ensemble tidak menambah performa.')
