import os
import torch
from torch import nn
from flask import Flask, render_template, request, jsonify
from lime.lime_text import LimeTextExplainer
from preprocess import bersihkan

NAMA = ['negatif', 'netral', 'positif']
torch.set_num_threads(2)

class BiLSTM(nn.Module):
    def __init__(self, n_vocab, emb=128, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(hidden * 2, 3)
    def forward(self, x):
        panjang = (x != 0).sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), panjang, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(self.drop(torch.cat((h[0], h[1]), dim=1)))

ck = torch.load('bilstm.pt', map_location='cpu')
vocab, cfg = ck['vocab'], ck.get('config', {})
bilstm = BiLSTM(len(vocab), cfg.get('emb', 128), cfg.get('hidden', 128))
bilstm.load_state_dict(ck['state'])
bilstm.eval()

def proba_lstm(teks):
    ids = []
    for t in teks:
        x = [vocab.get(k, 1) for k in bersihkan(t).split()][:64] or [1]
        ids.append(x + [0] * (64 - len(x)))
    with torch.no_grad():
        return torch.cat([bilstm(b).softmax(1) for b in torch.tensor(ids).split(128)]).numpy()

MODEL = {'BiLSTM': proba_lstm}
BERT_PATH = os.getenv('BERT_PATH', 'indobert_maxim')   # folder lokal atau ID model di Hugging Face Hub
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(BERT_PATH)
    bert = AutoModelForSequenceClassification.from_pretrained(BERT_PATH).eval()

    def proba_bert(teks):
        keluar, bersih = [], [bersihkan(t) for t in teks]
        with torch.no_grad():
            for i in range(0, len(bersih), 32):
                enc = tok(bersih[i:i+32], padding=True, truncation=True, max_length=96, return_tensors='pt')
                keluar.append(bert(**enc).logits.softmax(1))
        return torch.cat(keluar).numpy()
    MODEL = {'IndoBERT': proba_bert, 'BiLSTM': proba_lstm}
except Exception as e:
    print('IndoBERT tidak dimuat:', e)

app = Flask(__name__)

@app.get('/')
def index():
    return render_template('index.html', model=list(MODEL))

@app.post('/prediksi')
def prediksi():
    d = request.get_json(silent=True) or {}
    teks = str(d.get('teks', '')).strip()[:1000]
    fn = MODEL.get(d.get('model'))
    if not fn or not bersihkan(teks):
        return jsonify(error='Masukkan ulasan yang berisi kata.'), 400
    prob = fn([teks])[0]
    k = int(prob.argmax())
    exp = LimeTextExplainer(class_names=NAMA, random_state=42).explain_instance(
        teks, fn, labels=[k], num_features=8, num_samples=300)
    return jsonify(label=NAMA[k], prob=[float(p) for p in prob], kata=exp.as_list(label=k))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', 7860)))
