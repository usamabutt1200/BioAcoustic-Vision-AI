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

MORE = {
    "Craw": " Its grey neck and black body make it easy to spot, and it often moves in noisy groups near people.",
    "Bulbul": " It often perches in pairs on bushes and feeds on fruit and insects.",
    "Duck": " It spends much of its day feeding in ponds and lakes, often in flocks.",
    "Koyal": " The male is glossy black with red eyes, while the female is brown and spotted.",
    "Lion": " Males are known for their thick manes, while females do most of the hunting.",
    "Peacock": " Its loud call is often heard before rain, and it is the national bird of India.",
    "Pigeon": " It lives comfortably in cities and is known for its soft cooing.",
    "Rooster": " It has a bright red comb and guards its flock carefully.",
    "Sparrow": " It chirps constantly, moves in small groups and feeds mostly on seeds.",
}

# ---- Crisp SVG Icons (no dated emojis) ----
ICON_WAVE_HERO = """
<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#f4c452" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M2 12h2l2-5 4 10 3-8 3 6 2-3h4"/>
</svg>
"""

ICON_INFO = """
<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#5be0c2" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-3px;margin-right:6px;">
  <circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>
</svg>
"""

ICON_CHART = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#f4c452" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-4px;margin-right:8px;">
  <path d="M3 3v18h18"/><path d="M7 16v-5"/><path d="M12 16V8"/><path d="M17 16v-3"/>
</svg>
"""

ICON_SPARK = """
<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#f4c452" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-2px;margin-right:6px;">
  <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>
</svg>
"""

st.set_page_config(page_title="Sound of the Wild", page_icon="◈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg-deep: #071918;
  --bg-card: rgba(17, 48, 45, 0.58);
  --border-soft: rgba(244, 196, 82, 0.22);
  --border-subtle: rgba(255, 255, 255, 0.08);
  --gold: #f4c452;
  --mint: #5be0c2;
  --text-main: #f4f1e6;
  --text-muted: rgba(244, 241, 230, 0.68);
}

.stApp {
  background:
    radial-gradient(900px 420px at 50% -80px, rgba(91, 224, 194, 0.14), transparent 70%),
    radial-gradient(700px 380px at 85% 15%, rgba(244, 196, 82, 0.08), transparent 70%),
    var(--bg-deep);
  color: var(--text-main);
  font-family: 'Plus Jakarta Sans', sans-serif;
}

header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3.5rem; }

h1, h2, h3 {
  font-family: 'Fraunces', serif !important;
  color: var(--text-main) !important;
  letter-spacing: -0.02em;
}
label, .stApp p { color: var(--text-main); }

/* Hero Section */
.hero-wrap {
  text-align: center;
  padding: 0.6rem 0 1.8rem;
}
.hero-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 14px;
  border-radius: 999px;
  background: rgba(244, 196, 82, 0.10);
  border: 1px solid rgba(244, 196, 82, 0.28);
  color: var(--gold);
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-bottom: 12px;
}
.hero-title {
  font-family: 'Fraunces', serif;
  font-size: clamp(2.4rem, 5.5vw, 3.8rem);
  font-weight: 700;
  line-height: 1.08;
  margin: 0;
  background: linear-gradient(180deg, #fffdf6 20%, #d8e5df 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-sub {
  color: var(--text-muted);
  font-size: 1.04rem;
  margin-top: 10px;
}

/* Tabs */
button[data-baseweb="tab"] {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.94rem !important;
  color: var(--text-muted) !important;
  padding: 10px 22px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--gold) !important;
}
div[data-baseweb="tab-highlight"] {
  background-color: var(--gold) !important;
}

/* Result Card */
.result-card {
  background: var(--bg-card);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--border-soft);
  border-radius: 22px;
  padding: 28px 30px 24px;
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
  margin-bottom: 14px;
}
.eyebrow {
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--gold);
  margin-bottom: 4px;
}
.species-name {
  font-family: 'Fraunces', serif;
  font-size: clamp(2.5rem, 6vw, 4rem);
  font-weight: 700;
  line-height: 1.05;
  color: #fffdf5;
  margin: 2px 0 10px;
}
.conf-pill {
  display: inline-flex;
  align-items: center;
  padding: 5px 14px;
  border-radius: 999px;
  background: rgba(91, 224, 194, 0.12);
  border: 1px solid rgba(91, 224, 194, 0.32);
  color: var(--mint);
  font-weight: 600;
  font-size: 0.92rem;
  margin-bottom: 12px;
}
.about-box {
  background: rgba(8, 28, 26, 0.65);
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--mint);
  border-radius: 14px;
  padding: 16px 18px;
  margin-top: 14px;
  font-size: 0.98rem;
  line-height: 1.68;
  color: rgba(244, 241, 230, 0.92);
}

/* Section Heading */
.section-head {
  font-family: 'Fraunces', serif;
  font-size: 1.75rem;
  font-weight: 600;
  color: var(--text-main);
  margin: 2.2rem 0 0.8rem;
  padding-bottom: 0.45rem;
  border-bottom: 1px solid var(--border-subtle);
}

/* Media Frame */
[data-testid="stImage"] img {
  border-radius: 22px;
  border: 1px solid var(--border-soft);
  box-shadow: 0 22px 52px rgba(0, 0, 0, 0.48);
  max-height: 500px;
  object-fit: cover;
  width: 100%;
}

/* Progress bar accent */
div[data-testid="stProgress"] > div > div > div > div {
  background: linear-gradient(90deg, #5be0c2, #f4c452);
}

/* Alerts & Uploader polish */
div[data-testid="stFileUploader"] {
  background: var(--bg-card);
  border: 1px dashed rgba(244, 196, 82, 0.35);
  border-radius: 16px;
  padding: 12px;
}
div[data-testid="stAlert"] {
  border-radius: 14px;
  border: 1px solid var(--border-subtle);
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=len(ckpt["classes"]),
    )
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
    mel = librosa.feature.melspectrogram(
        y=clip, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, fmax=FMAX
    )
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
    meta = requests.get(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{page}",
        headers=headers,
        timeout=10,
    )
    meta.raise_for_status()
    thumb = meta.json().get("thumbnail", {}).get("source")
    if not thumb:
        raise ValueError("Thumbnail not found in Wikipedia response.")
    img = requests.get(thumb, headers=headers, timeout=10)
    img.raise_for_status()
    return img.content


@st.cache_data(show_spinner=False)
def speak(text):
    buf = io.BytesIO()
    gTTS(text, lang="en").write_to_fp(buf)
    return buf.getvalue()


def style(fig, ax, title):
    fig.patch.set_facecolor("#0b2422")
    ax.set_facecolor("#10302d")
    ax.set_title(title, color="#f4f1e6", loc="left", fontweight="bold", fontsize=11.5, pad=10)
    ax.tick_params(colors="#cbd6d1", labelsize=9)
    ax.xaxis.label.set_color("#cbd6d1")
    ax.yaxis.label.set_color("#cbd6d1")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#25534e")
    ax.grid(axis="x", color="#224b46", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)


def show(fig):
    fig.tight_layout(pad=1.2)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---- Header ----
st.markdown(f"""
<div class="hero-wrap">
  <div class="hero-badge">{ICON_WAVE_HERO} Acoustic AI Classifier</div>
  <h1 class="hero-title">Sound of the Wild</h1>
  <div class="hero-sub">Record or upload a call, and identify the species in seconds.</div>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Put best_bird_model.pth in the same folder as app.py.")
    st.stop()

model, classes = load_model()

mic_tab, file_tab = st.tabs(["Record Live", "Upload Audio"])
with mic_tab:
    recorded = st.audio_input("Tap the microphone to record a clear call.")
with file_tab:
    uploaded = st.file_uploader("Choose an audio file", type=["wav", "mp3", "ogg", "flac"])

source = uploaded or recorded   # remove the uploaded file to use the mic again
if source is None:
    st.info(f"Record about {DURATION} seconds of clear sound to begin.")
    st.stop()

try:
    data = preprocess(source.getvalue())
except Exception:
    st.error("This audio could not be read. Try a standard WAV file.")
    st.stop()

if data is None:
    st.warning("The audio is silent. Move closer and record again.")
    st.stop()

clip, logmel, x = data

with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0].numpy()

best = int(probs.argmax())
label = classes[best]
conf = float(probs[best]) * 100

name, page, about = INFO.get(label, (label, label, "Wildlife species detected from audio."))
about += MORE.get(label, "")

# ---- Results ----
left, right = st.columns([1, 1.08], gap="large")

with left:
    try:
        st.image(photo_for(label, page), use_container_width=True)
    except Exception:
        st.caption(f"Photo not available. Add images/{label}.jpg to display one.")

with right:
    st.markdown(f"""
    <div class="result-card">
      <div class="eyebrow">{ICON_SPARK} Identified Species</div>
      <div class="species-name">{name}</div>
      <div class="conf-pill">{conf:.2f}% confidence</div>
      <div class="about-box">{ICON_INFO}{about}</div>
    </div>
    """, unsafe_allow_html=True)

    st.progress(min(max(conf / 100, 0.0), 1.0))

    if conf < 60:
        st.warning("Low confidence. Try a clearer recording with less background noise.")

    try:
        st.audio(
            speak(f"This is a {name}. Confidence {conf:.0f} percent. {about}"),
            format="audio/mp3",
            autoplay=True,
        )
    except Exception:
        st.caption("Voice playback is unavailable. Check your internet connection.")

# ---- Acoustic Analysis ----
st.markdown(f'<div class="section-head">{ICON_CHART}Sound Analysis</div>', unsafe_allow_html=True)

wave_col, mel_col = st.columns(2, gap="large")

fig, ax = plt.subplots(figsize=(6, 3.4))
librosa.display.waveshow(clip, sr=SR, ax=ax, color="#5be0c2", linewidth=0.9)
style(fig, ax, "Captured Audio Waveform")
with wave_col:
    show(fig)

fig, ax = plt.subplots(figsize=(6, 3.4))
librosa.display.specshow(
    logmel, sr=SR, hop_length=HOP, x_axis="time", y_axis="mel", fmax=FMAX, cmap="magma", ax=ax
)
style(fig, ax, "Log-Mel Spectrogram")
with mel_col:
    show(fig)

order = np.argsort(probs)
fig, ax = plt.subplots(figsize=(12, 3.8))
bar_labels = [INFO.get(classes[i], (classes[i],))[0] for i in order]
bars = ax.barh(
    bar_labels,
    probs[order] * 100,
    color=["#f4c452" if i == best else "#2b6f66" for i in order],
    height=0.68,
)
ax.bar_label(bars, fmt="%.1f%%", color="#f4f1e6", padding=5, fontsize=9.5)
ax.set_xlim(0, 114)
style(fig, ax, f"Confidence Distribution Across All {len(classes)} Classes")
show(fig)
