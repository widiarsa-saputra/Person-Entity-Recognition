import streamlit as st
import os
import spacy
from spacy import displacy
from spacy.tokens import Span
import tempfile
from bs4 import BeautifulSoup
import fasttext
import re
import joblib
import pycrfsuite

# Menambahkan styling CSS untuk latar belakang dan tombol
st.markdown("""
    <style>
        .stButton > button {
            background-color: #007bff;  /* Biru */
            color: white;
            border-radius: 5px;
            padding: 10px 20px;
            font-size: 16px;
        }
        .stButton > button:hover {
            background-color: #0056b3;  /* Biru lebih gelap saat hover */
            border-color: white;
            color: white;
        }
        .stTextInput>div>div>input {
            padding: 10px;
            border-radius: 5px;
            background-color: white;
            height: 200px;
            color: black;
            border-radius: 3px;
            border: 2px solid #90b7e0;
            text-align: center;  /* Mengatur teks agar berada di tengah horizontal */
            vertical-align: middle;  /* Mengatur teks agar berada di tengah vertikal */
            display: flex;
            justify-content: center;
            align-items: center;
        }
        #balinese-person-entity>div>span {
            font-size: 60px;    
        }
    </style>
""", unsafe_allow_html=True)

def remove_punctuation(text):
    """
    Fungsi ini digunakan untuk membersihkan kata dari tanda baca menggunakan pustaka regex
    [^\w\s] artinya mencocokkan seluruh character yang bukan huruf (\w) atau spasi (\s)
    """
    return re.sub(r'[^\w\s]', '', text)

def word_embedding(word, model):
    return f'{list(model.get_word_vector(word))}'

def word2features_pos(sent, i, model):
    """
    fungsi ini digunakan untuk membentuk feature input pada pos
    sent => list kata yang berisikan [word]
    i => index dari kata saat ini
    model => merupakan model word_embedding yang dipanggil untuk mendapatkan vektor kata
    """
    word = sent[i][0]
    features = {
        'bias':1.0,
        'word': word,
        'emb_word': word_embedding(word, model), 
        'is_first' : i == 0,
        'is_last' : i == len(sent)-1,
        'is_title' : word[0].upper() == word[0],
        'isupper' : word.upper() == word,
        'islower' : word.lower() == word,
        'prefix-1' : word[0],
        'prefix-2' : word[:2],
        'suffix-1' : word[-1],
        'suffix-2' : word[-2:],

        'prev_word-1': '' if i == 0 else (sent[i-1][0]),
        'prev_word-1_prefix-1' : '' if i == 0 else (sent[i-1][0][0]),
        'prev_word-1_prefix-2' : '' if i == 0 else (sent[i-1][0][:2]),
        'prev_word-1_suffix-1' : '' if i == 0 else (sent[i-1][0][-1]),
        'prev_word-1_suffix-2' : '' if i == 0 else (sent[i-1][0][-2:]),

        'prev_word-2' : (sent[i-2][0]) if i > 1 else '',
        'prev_word-2_prefix-1' : (sent[i-2][0][0]) if i > 1 else '',
        'prev_word-2_prefix-2' : (sent[i-2][0][:2]) if i > 1 else '',
        'prev_word-2_suffix-1' : (sent[i-2][0][-1]) if i > 1 else '',
        'prev_word-2_suffix-2' : (sent[i-2][0][-2:]) if i > 1 else '',

        'next_word-1' : '' if i == len(sent)-1 else (sent[i+1][0]),
        'next_word-1_prefix-1' : '' if i == len(sent)-1 else (sent[i+1][0][0]),
        'next_word-1_prefix-2' : '' if i == len(sent)-1 else (sent[i+1][0][:2]),
        'next_word-1_suffix-1' : '' if i == len(sent)-1 else (sent[i+1][0][-1]),
        'next_word-1_suffix-2' : '' if i == len(sent)-1 else (sent[i+1][0][-2:]),

        'next_word-2' : (sent[i+2][0]) if i < len(sent)-2 else '',
        'next_word-2_prefix-1' : (sent[i+2][0][0]) if i < len(sent)-2 else '',
        'next_word-2_prefix-2' : (sent[i+2][0][:2]) if i < len(sent)-2 else '',
        'next_word-2_suffix-1' : (sent[i+2][0][-1]) if i < len(sent)-2 else '',
        'next_word-2_suffix-2' : (sent[i+2][0][-2:]) if i < len(sent)-2 else '',

        'emb_prev_word-1': '' if i == 0 else word_embedding(sent[i-1][0], model),
        'emb_prev_word-1_prefix-2' : '' if i == 0 else word_embedding(sent[i-1][0][:2], model),
        'emb_prev_word-1_suffix-2' : '' if i == 0 else word_embedding(sent[i-1][0][-2:], model),

        'emb_prev_word-2' : word_embedding(sent[i-2][0], model) if i > 1 else '',
        'emb_prev_word-2_prefix-2' : word_embedding(sent[i-2][0][:2], model) if i > 1 else '',
        'emb_prev_word-2_suffix-2' : word_embedding(sent[i-2][0][-2:], model) if i > 1 else '',

        'emb_next_word-1' : '' if i == len(sent)-1 else word_embedding(sent[i+1][0], model),

        'emb_next_word-1_prefix-2' : '' if i == len(sent)-1 else word_embedding(sent[i+1][0][:2], model),
        'emb_next_word-1_suffix-2' : '' if i == len(sent)-1 else word_embedding(sent[i+1][0][-2:], model),

        'emb_next_word-2' : word_embedding(sent[i+2][0], model) if i < len(sent)-2 else '',
        'emb_next_word-2_prefix-2' : word_embedding(sent[i+2][0][:2], model) if i < len(sent)-2 else '',
        'emb_next_word-2_suffix-2' : word_embedding(sent[i+2][0][-2:], model) if i < len(sent)-2 else '',

    }
                
    return features


def sent2features_pos(sent, model):
    """
    fungsi ini merupakan fungsi untuk memanggil fungsi feature dan mengembalikan feature kata pada kalimat
    """
    return [word2features_pos(sent, i, model) for i in range(len(sent))  if sent[i][0] != '.']

def word2features(sent, i, model):
    word = sent[i][0]
    pos = sent[i][1]
    features = {
        'bias':1.0,
        'word': word,
        'emb_word': word_embedding(word, model), #need implementation
        'is_first' : i == 0,
        'is_last' : i == len(sent)-1,
        'is_title' : word[0].upper() == word[0],
        'isupper' : word.upper() == word,
        'islower' : word.lower() == word,
        'prefix-1' : word[0],
        'prefix-2' : word[:2],
        'suffix-1' : word[-1],
        'suffix-2' : word[-2:],
        'pos' : pos,

        'prev_word-1': '' if i == 0 else (sent[i-1][0]),
        'prev_word-1_prefix-1' : '' if i == 0 else (sent[i-1][0][0]),
        'prev_word-1_prefix-2' : '' if i == 0 else (sent[i-1][0][:2]),
        'prev_word-1_suffix-1' : '' if i == 0 else (sent[i-1][0][-1]),
        'prev_word-1_suffix-2' : '' if i == 0 else (sent[i-1][0][-2:]),

        'prev_word-2' : (sent[i-2][0]) if i > 1 else '',
        'prev_word-2_prefix-1' : (sent[i-2][0][0]) if i > 1 else '',
        'prev_word-2_prefix-2' : (sent[i-2][0][:2]) if i > 1 else '',
        'prev_word-2_suffix-1' : (sent[i-2][0][-1]) if i > 1 else '',
        'prev_word-2_suffix-2' : (sent[i-2][0][-2:]) if i > 1 else '',

        'next_word-1' : '' if i == len(sent)-1 else (sent[i+1][0]),
        'next_word-1_prefix-1' : '' if i == len(sent)-1 else (sent[i+1][0][0]),
        'next_word-1_prefix-2' : '' if i == len(sent)-1 else (sent[i+1][0][:2]),
        'next_word-1_suffix-1' : '' if i == len(sent)-1 else (sent[i+1][0][-1]),
        'next_word-1_suffix-2' : '' if i == len(sent)-1 else (sent[i+1][0][-2:]),

        'next_word-2' : (sent[i+2][0]) if i < len(sent)-2 else '',
        'next_word-2_prefix-1' : (sent[i+2][0][0]) if i < len(sent)-2 else '',
        'next_word-2_prefix-2' : (sent[i+2][0][:2]) if i < len(sent)-2 else '',
        'next_word-2_suffix-1' : (sent[i+2][0][-1]) if i < len(sent)-2 else '',
        'next_word-2_suffix-2' : (sent[i+2][0][-2:]) if i < len(sent)-2 else '',

        'emb_prev_word-1': '' if i == 0 else word_embedding(sent[i-1][0], model),
        'emb_prev_word-1_prefix-2' : '' if i == 0 else word_embedding(sent[i-1][0][:2], model),
        'emb_prev_word-1_suffix-2' : '' if i == 0 else word_embedding(sent[i-1][0][-2:], model),

        'emb_prev_word-2' : word_embedding(sent[i-2][0], model) if i > 1 else '',
        'emb_prev_word-2_prefix-2' : word_embedding(sent[i-2][0][:2], model) if i > 1 else '',
        'emb_prev_word-2_suffix-2' : word_embedding(sent[i-2][0][-2:], model) if i > 1 else '',

        'emb_next_word-1' : '' if i == len(sent)-1 else word_embedding(sent[i+1][0], model),

        'emb_next_word-1_prefix-2' : '' if i == len(sent)-1 else word_embedding(sent[i+1][0][:2], model),
        'emb_next_word-1_suffix-2' : '' if i == len(sent)-1 else word_embedding(sent[i+1][0][-2:], model),

        'emb_next_word-2' : word_embedding(sent[i+2][0], model) if i < len(sent)-2 else '',
        'emb_next_word-2_prefix-2' : word_embedding(sent[i+2][0][:2], model) if i < len(sent)-2 else '',
        'emb_next_word-2_suffix-2' : word_embedding(sent[i+2][0][-2:], model) if i < len(sent)-2 else '',


        'prev_pos-1': '' if i == 0 else sent[i-1][1],
        'prev_pos-2' : sent[i-2][1] if i > 1 else '',

        'next_pos-1' : '' if i == len(sent)-1 else sent[i+1][1],
        'next_pos-2' : sent[i+2][1] if i < len(sent)-2 else '',
    }
                
    return features


def sent2features(sent, model):
    return [word2features(sent, i, model) for i in range(len(sent)) if sent[i][0] != '.']


def predict(sentence, model_ner, model_pos, emb_model):
    """
    fungsi ini digunakan untuk mencari nilai ner dari input user
    sentence => string kalimat dari user
    model_ner => model pycrfsuite yang telah dilatih
    model_pos => model pycrfsuite yang telah dilatih
    emb_model => model embedding yang telah dilatih
    """

    sentence_split = sentence.split()
    
    pos = model_pos.tag(sent2features_pos(sentence_split, emb_model))
    print(pos)

    ner = model_ner.predict([sent2features(list(zip(sentence_split, pos)), emb_model)])

    return ner

def cust_entities(sent, tagger, pos_tagger, emb_model):
    """
    fungsi ini digunakan untuk memanggil fungsi predict dan membentuk custom entities 
    pada display spacy dengan menyesuaikan data diperlukan untuk visualisasi menggunakan 
    displacy. 
    index_from => index awal suatu entitas dimulai, nilai bisa lebih dari satu (B-)
    index_end => index akhir suatu entitas berakhir, nilai bisa lebih dari satu (B- or I-)
    """

    entity_tags = predict(sent, tagger, pos_tagger, emb_model)
    nlp = spacy.blank("id") 
    doc = nlp(sent)
    tokens = sent.split()

    custom_ents = []
    start = None    
    end = None
    ent_label = None

    for i, tag in enumerate(entity_tags[0]):
        if tag.startswith("B-"):
            # simpan entitas sebelumnya jika ada
            if start is not None:
                word_entity = ' '.join(tokens[start:end])
                custom_ents.append((start, end, ent_label, word_entity))

            # mulai entitas baru
            start = i
            end = i + 1
            ent_label = tag[2:]  # ambil label tanpa "B-"
        
        elif tag.startswith("I-") and ent_label == tag[2:]:
            # lanjutan dari entitas yang sedang berlangsung
            end += 1
        else:
            # tag O atau I-label yang tidak sesuai
            if start is not None:
                word_entity = ' '.join(tokens[start:end])
                custom_ents.append((start, end, ent_label, word_entity))
                start = None
                end = None
                ent_label = None

    # cek entitas terakhir
    if start is not None:
        word_entity = ' '.join(tokens[start:end])
        custom_ents.append((start, end, ent_label, word_entity))

    return custom_ents, doc

def visualize(custom_ents, doc):
    """
    fungsi ini digunakan untuk visualisasi ke web page menggunakan displacy
    """
    ents = [Span(doc, start, end, label=label) for start, end, label, _ in custom_ents]
    doc.ents = ents

    with tempfile.NamedTemporaryFile(delete=False, mode="w", encoding="utf-8") as tmpfile:
        html = displacy.render(doc, style="ent", page=True)
        tmpfile.write(html)
        tmpfile.close()

        with open(tmpfile.name, "r", encoding="utf-8") as f:
            html_content = f.read()

            soup = BeautifulSoup(html_content, 'html.parser')
            entities_div = soup.find_all("div", class_="entities")

            cleaned_html = ''.join(str(div) for div in entities_div)

            st.markdown(cleaned_html, unsafe_allow_html=True)

# Streamlit UI

st.title("PERSON ENTITY DETECTION")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(BASE_DIR, '..'))
MODEL_PATH = os.path.join(PARENT_DIR,'assets', 'best_crf_model.pkl')
EMB_PATH = os.path.join(PARENT_DIR, 'assets', 'model_fasttext.bin')
POS_PATH = os.path.join(PARENT_DIR, 'assets', 'person_balinese_pos_2.crfsuite')

emb_model = fasttext.load_model(EMB_PATH)
pos_model = pycrfsuite.Tagger()
pos_model.open(POS_PATH)
crf = joblib.load(MODEL_PATH)

user_input = st.text_area(
label="Masukkan Teks Anda",               # label terlihat
placeholder="Contoh: Sawireh sada pepes ia magendingan buka keto ajaka dadua jani kapineh-pinehin gendinge ento ban i pekak dukuh",  # teks abu-abu sebagai petunjuk
height=150                                 # opsional: tinggi textarea
)
clean_input = (remove_punctuation(user_input))

col1, col2 = st.columns([8, 1])  # Two columns, with second column smaller
with col2:
    button = st.button("Cek")
if button:
    if user_input:
        # Predict entities from the input text
        with st.spinner("Memproses... Harap tunggu"):
            custom_ents, doc = cust_entities(clean_input, crf, pos_model, emb_model)
            print(custom_ents)

        # Display results
        if custom_ents:
            st.write(" ")
            st.markdown("---")
            visualize(custom_ents, doc)
        else:
            st.write("Tidak ada entitas yang terdeteksi.")
    else:
        st.write("Masukkan teks terlebih dahulu.")