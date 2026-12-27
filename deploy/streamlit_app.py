import os, sys
import streamlit as st
from lime.lime_text import LimeTextExplainer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# GANTI dengan ID model milikmu di Hugging Face
os.environ.setdefault('BERT_PATH', 'USERNAME/indobert-maxim')

st.set_page_config(page_title='Sentimen Maxim', page_icon='🌸', layout='centered')
st.markdown("""<style>
.stApp{background:#fff6f9;color:#5a3342} h1,h2,h3{color:#e96d94}
.stButton button{background:#e96d94;color:#fff;border:0;width:100%}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner='Memuat model…')
def muat():
    from app import MODEL, NAMA      # memakai model yang sama dengan web Flask
    return MODEL, NAMA

MODEL, NAMA = muat()
st.title('🌸 Sentimen Ulasan Maxim')
if 'IndoBERT' not in MODEL:
    st.warning('IndoBERT gagal dimuat. Periksa ID model Hugging Face.')

teks = st.text_area('Tulis ulasan', 'driver nya ramah tapi aplikasinya sering error', max_chars=1000)
pilih = st.selectbox('Model', list(MODEL))

if st.button('Analisis 💗') and teks.strip():
    fn = MODEL[pilih]
    with st.spinner('Menganalisis…'):
        prob = fn([teks])[0]
        k = int(prob.argmax())
        exp = LimeTextExplainer(class_names=NAMA, random_state=42).explain_instance(
            teks, fn, labels=[k], num_features=8, num_samples=100)
    st.subheader(f'Sentimen: {NAMA[k]}')
    for nama, p in zip(NAMA, prob):
        st.progress(float(p), text=f'{nama} {p:.1%}')
    st.subheader('Kata berpengaruh (LIME)')
    for kata, w in exp.as_list(label=k):
        st.markdown(f"{'🟢' if w > 0 else '🔴'} **{kata}** {w:.3f}")

st.subheader('Performa pada data uji')
st.table({'Model': ['BiLSTM', 'IndoBERT', 'Ensemble'], 'Accuracy': ['85,69%', '91,21%', '91,21%'],
          'F1 macro': ['0,6022', '0,6637', '0,6615']})
