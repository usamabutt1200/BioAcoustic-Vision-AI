import io
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st
import timm
import torch
from gtts import gTTS

# ---- Audio settings: same as the training notebook ----
SR = 22050
DURATION = 5          # seconds
N_MELS = 128
FMAX = 8000
N_FFT = 2048
HOP = 512

BASE = Path(__file__).parent
MODEL_PATH = BASE / "best_bird_model.pth"

# label: (display name, Wikipedia page, description)
INFO = {
    "Bulbul": ("Bulbul", "Red-vented_bulbul", "A lively songbird with a small crest, known for its cheerful calls in gardens."),
    "Craw": ("Crow", "House_crow", "A very clever bird that can solve problems and remember faces."),
    "Duck": ("Duck", "Mallard", "A water bird with webbed feet and waterproof feathers. Its quack is famous."),
    "Koyal": ("Koyal", "Asian_koel", "Famous for its sweet call in spring and summer. It lays eggs in other birds' nests."),
    "Lion": ("Lion", "Lion", "A big cat that lives in groups called prides. Its roar can be heard kilometres away."),
    "Peacock": ("Peacock", "Indian_peafowl", "Known for its colourful train of feathers, which the male spreads to impress."),
    "Pigeon": ("Pigeon", "Rock_dove", "A calm bird with a strong sense of direction, once used to carry messages."),
    "Rooster": ("Rooster", "Rooster", "A male chicken, well known for crowing at dawn."),
    "Sparrow": ("Sparrow", "House_sparrow", "A small, friendly bird that often lives close to people."),
}

MORE = {'Craw': ' Its grey neck and black body make it easy to spot, and it often moves in noisy groups near people.', 'Bulbul': ' It often perches in pairs on bushes and feeds on fruit and insects.', 'Duck': ' It spends much of its day feeding in ponds and lakes, often in flocks.', 'Koyal': ' The male is glossy black with red eyes, while the female is brown and spotted.', 'Lion': ' Males are known for their thick manes, while females do most of the hunting.', 'Peacock': ' Its loud call is often heard before rain, and it is the national bird of India.', 'Pigeon': ' It lives comfortably in cities and is known for its soft cooing.', 'Rooster': ' It has a bright red comb and guards its flock carefully.', 'Sparrow': ' It chirps constantly, moves in small groups and feeds mostly on seeds.'}

st.set_page_config(page_title="Sound of the Wild", page_icon="🦚", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;800&family=Figtree:wght@400;600&display=swap');
.stApp {background:#0d2b2a; color:#f3efe2; font-family:'Figtree',sans-serif;}
header[data-testid="stHeader"] {background:transparent;}
h1,h2,h3 {font-family:'Fraunces',serif !important; color:#f3efe2 !important;}
label, .stApp p {color:#f3efe2;}
.result {text-align:center; padding:12px 0;}
.result .name {font-family:'Fraunces',serif; font-size:clamp(2.6rem,9vw,4.5rem); font-weight:800;
  color:#ffc94d; text-shadow:0 0 28px rgba(255,201,77,.45); line-height:1.1;}
.result .score {font-size:1.3rem; color:#5fe0c0; font-weight:600;}
.about {background:linear-gradient(150deg,#17453f,#102f2d); border:1px solid rgba(255,201,77,.35);
  border-radius:16px; padding:20px 24px; margin:10px 0 18px; font-size:1.05rem; line-height:1.7;}
.block-container {max-width:1150px; padding-top:2.5rem;}
[data-testid="stImage"] img {border-radius:20px; border:2px solid #ffc94d;
  box-shadow:0 18px 45px rgba(0,0,0,.45); max-height:520px; object-fit:cover;}
.stApp h1 {text-align:center; font-size:clamp(2.4rem,6vw,3.8rem);}
.intro {text-align:center; opacity:.8; margin-bottom:24px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = timm.create_model("efficientnet_b0", pretrained=False,
                              num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["classes"]


def preprocess(raw):
    y, _ = librosa.load(io.BytesIO(raw), sr=SR, mono=True)
    if y.size == 0 or np.abs(y).max() < 0.01:
        return None
    trimmed, _ = librosa.effects.trim(y, top_db=30)
    if len(trimmed) >= int(0.5 * SR):
        y = trimmed
    size = SR * DURATION
    clip = np.pad(y, (0, size - len(y)), mode="wrap") if len(y) < size else y[:size]
    mel = librosa.feature.melspectrogram(y=clip, sr=SR, n_fft=N_FFT,
                                         hop_length=HOP, n_mels=N_MELS, fmax=FMAX)
    logmel = librosa.power_to_db(mel, ref=np.max)
    x = (logmel - logmel.min()) / (logmel.max() - logmel.min() + 1e-8)
    x = torch.tensor(np.stack([x, x, x]).astype(np.float32))[None]
    return clip, logmel, x


@st.cache_data(show_spinner=False)
def photo_for(label, page):
    local = BASE / "images" / f"{label}.jpg"   # your own photo wins
    if local.exists():
        return local.read_bytes()
    headers = {"User-Agent": "SoundOfTheWild/1.0 (student project)"}
    meta = requests.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{page}",
                        headers=headers, timeout=10)
    meta.raise_for_status()
    img = requests.get(meta.json()["thumbnail"]["source"], headers=headers, timeout=10)
    img.raise_for_status()
    return img.content


@st.cache_data(show_spinner=False)
def speak(text):
    buf = io.BytesIO()
    gTTS(text, lang="en").write_to_fp(buf)
    return buf.getvalue()


def style(fig, ax, title):
    fig.patch.set_facecolor("#0d2b2a")
    ax.set_facecolor("#143c39")
    ax.set_title(title, color="#f3efe2", loc="left", fontweight="bold")
    ax.tick_params(colors="#f3efe2")
    ax.xaxis.label.set_color("#f3efe2")
    ax.yaxis.label.set_color("#f3efe2")


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


st.title("🦚 Sound of the Wild")
st.markdown('<div class="intro">Record or upload a call, and find out who is speaking.</div>', unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Put best_bird_model.pth in the same folder as app.py.")
    st.stop()
model, classes = load_model()

mic_tab, file_tab = st.tabs(["🎙️ Record", "📁 Upload"])
with mic_tab:
    recorded = st.audio_input("Tap the mic. Live waves appear while you record.")
with file_tab:
    uploaded = st.file_uploader("Choose an audio file", type=["wav", "mp3", "ogg", "flac"])

source = uploaded or recorded   # remove the uploaded file to use the mic again
if source is None:
    st.info(f"Record about {DURATION} seconds of clear sound to begin.")
    st.stop()

try:
    data = preprocess(source.getvalue())
except Exception:
    st.error("This audio could not be read. Try a WAV file.")
    st.stop()
if data is None:
    st.warning("The audio is silent. Move closer and record again.")
    st.stop()
clip, logmel, x = data

with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0].numpy()
best = int(probs.argmax())
label, conf = classes[best], float(probs[best]) * 100
name, page, about = INFO[label]
about += MORE[label]

left, right = st.columns(2, gap="large")

with left:
    try:
        st.image(photo_for(label, page), use_container_width=True)
    except Exception:
        st.caption(f"Photo not available. Add images/{label}.jpg to show one.")

with right:
    st.markdown(f"""<div class="result"><div>Identified species</div>
<div class="name">{name}</div><div class="score">{conf:.2f}% confidence</div></div>""",
                unsafe_allow_html=True)
    st.progress(min(conf / 100, 1.0))
    if conf < 60:
        st.warning("Low confidence. Try a clearer recording with less noise.")
    st.markdown(f'<div class="about">{about}</div>', unsafe_allow_html=True)
    try:
        st.audio(speak(f"This is a {name}. Confidence {conf:.0f} percent. {about}"),
                 format="audio/mp3", autoplay=True)
    except Exception:
        st.caption("Voice is unavailable. Check your internet connection.")

st.header("Sound analysis")

wave_col, mel_col = st.columns(2, gap="large")

fig, ax = plt.subplots(figsize=(6, 3.4))
librosa.display.waveshow(clip, sr=SR, ax=ax, color="#5fe0c0")
style(fig, ax, "Captured audio waveform")
with wave_col:
    show(fig)

fig, ax = plt.subplots(figsize=(6, 3.4))
librosa.display.specshow(logmel, sr=SR, hop_length=HOP, x_axis="time",
                         y_axis="mel", fmax=FMAX, cmap="magma", ax=ax)
style(fig, ax, "Log-Mel spectrogram")
with mel_col:
    show(fig)

order = np.argsort(probs)
fig, ax = plt.subplots(figsize=(12, 3.8))
bars = ax.barh([INFO[classes[i]][0] for i in order], probs[order] * 100,
               color=["#ffc94d" if i == best else "#3c8f80" for i in order])
ax.bar_label(bars, fmt="%.1f%%", color="#f3efe2", padding=3)
ax.set_xlim(0, 115)
style(fig, ax, "Confidence for all 9 classes")
show(fig)
