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

# ---- Luminous SVG Icons ----
ICON_PULSE = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ffe07d" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="filter:drop-shadow(0 0 6px rgba(255,214,90,0.9));">
  <path d="M2 12h3l2.5-6 4 12 3-9 2.5 5H22"/>
</svg>
"""

ICON_SPARK_GLOW = """
<svg width="16" height="16" viewBox="0 0 24 24" fill="#ffe07d" stroke="#fff6cc" stroke-width="1.2" style="vertical-align:-2px;margin-right:6px;filter:drop-shadow(0 0 8px rgba(255,210,70,0.95));">
  <polygon points="12 2 14.9 8.6 22 9.3 16.6 14 18.2 21 12 17.3 5.8 21 7.4 14 2 9.3 9.1 8.6 12 2"/>
</svg>
"""

ICON_WAVE_BADGE = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#5effdf" stroke-width="2.2" stroke-linecap="round" style="vertical-align:-4px;margin-right:8px;filter:drop-shadow(0 0 8px rgba(94,255,223,0.85));">
  <path d="M4 15v-6"/><path d="M9 19v-14"/><path d="M14 17v-10"/><path d="M19 14v-4"/>
</svg>
"""

ICON_MIC_GLOW = """
<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#5effdf" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-3px;margin-right:7px;filter:drop-shadow(0 0 7px rgba(94,255,223,0.9));">
  <rect x="9" y="2" width="6" height="11" rx="3"/><path d="M5 10a7 7 0 0 0 14 0"/><path d="M12 17v5"/><path d="M8 22h8"/>
</svg>
"""

ICON_VOICE_GLOW = """
<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#ffe07d" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-3px;margin-right:7px;filter:drop-shadow(0 0 7px rgba(255,224,125,0.9));">
  <path d="M11 5L6 9H2v6h4l5 4V5z"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>
</svg>
"""

st.set_page_config(page_title="Sound of the Wild", page_icon="✦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

.stApp {
  background:
    radial-gradient(circle at 18% 12%, rgba(56, 245, 206, 0.24), transparent 36%),
    radial-gradient(circle at 84% 16%, rgba(255, 204, 77, 0.24), transparent 38%),
    radial-gradient(circle at 50% 88%, rgba(45, 168, 255, 0.16), transparent 45%),
    linear-gradient(160deg, #072229 0%, #0b363a 52%, #06181f 100%);
  color: #f7fffd;
  font-family: 'Plus Jakarta Sans', sans-serif;
}

header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3.5rem; }
label, .stApp p { color: #f2fffc; }

/* Glowing Hero */
.hero {
  text-align: center;
  padding: 1.4rem 1.5rem 2rem;
  margin-bottom: 1.2rem;
  border-radius: 28px;
  background: linear-gradient(135deg, rgba(255,255,255,0.09), rgba(56,245,206,0.06));
  border: 1px solid rgba(120, 255, 228, 0.32);
  box-shadow:
    0 0 40px rgba(56, 245, 206, 0.14),
    inset 0 1px 0 rgba(255, 255, 255, 0.22);
}
.hero-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 16px;
  border-radius: 999px;
  background: linear-gradient(90deg, rgba(255,209,82,0.22), rgba(56,245,206,0.22));
  border: 1px solid rgba(255, 224, 125, 0.65);
  box-shadow: 0 0 20px rgba(255, 209, 82, 0.28);
  color: #fff2b2;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.11em;
  text-transform: uppercase;
}
.hero-title {
  font-family: 'Fraunces', serif;
  font-size: clamp(2.6rem, 6vw, 4.3rem);
  font-weight: 800;
  margin: 0.65rem 0 0.35rem;
  line-height: 1.05;
  background: linear-gradient(90deg, #ffffff 0%, #85ffea 48%, #ffe07d 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  filter: drop-shadow(0 0 22px rgba(94, 255, 223, 0.28));
}
.hero-sub {
  color: rgba(235, 255, 250, 0.86);
  font-size: 1.06rem;
  margin: 0;
}

/* Radiant Tabs */
div[data-baseweb="tab-list"] {
  gap: 10px;
  background: rgba(255, 255, 255, 0.05);
  padding: 6px;
  border-radius: 16px;
  border: 1px solid rgba(120, 255, 228, 0.22);
}
button[data-baseweb="tab"] {
  border-radius: 12px !important;
  font-weight: 700 !important;
  color: rgba(235, 255, 250, 0.75) !important;
  padding: 10px 24px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, rgba(56,245,206,0.24), rgba(255,212,92,0.24)) !important;
  color: #fff6c7 !important;
  box-shadow: 0 0 18px rgba(56, 245, 206, 0.28);
}
div[data-baseweb="tab-highlight"] { display: none !important; }

/* Premium Recorder Box */
.recorder-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 0.9rem 0 0.55rem;
  padding: 10px 16px;
  border-radius: 16px;
  background: linear-gradient(90deg, rgba(56,245,206,0.14), rgba(255,224,125,0.08));
  border: 1px solid rgba(94, 255, 223, 0.42);
  box-shadow: 0 0 22px rgba(56, 245, 206, 0.14);
}
.recorder-title {
  font-weight: 700;
  font-size: 0.95rem;
  color: #eafffa;
  letter-spacing: 0.02em;
}
.recorder-tag {
  font-size: 0.75rem;
  font-weight: 700;
  color: #ffe07d;
  padding: 3px 10px;
  border-radius: 999px;
  background: rgba(255, 224, 125, 0.14);
  border: 1px solid rgba(255, 224, 125, 0.45);
}
div[data-testid="stAudioInput"] {
  background: linear-gradient(145deg, rgba(255,255,255,0.11), rgba(20,98,104,0.28)) !important;
  border: 1.5px solid rgba(94, 255, 223, 0.58) !important;
  border-radius: 22px !important;
  padding: 14px 16px !important;
  box-shadow:
    0 0 28px rgba(56, 245, 206, 0.20),
    inset 0 0 18px rgba(94, 255, 223, 0.08) !important;
}

/* Premium Auto Text-to-Speech Box */
.tts-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 14px;
  padding: 14px 18px 10px;
  border-radius: 22px 22px 0 0;
  background: linear-gradient(135deg, rgba(255,224,125,0.18), rgba(56,245,206,0.16));
  border: 1.5px solid rgba(255, 224, 125, 0.62);
  border-bottom: none;
  box-shadow: 0 0 28px rgba(255, 212, 92, 0.20);
}
.tts-title {
  font-weight: 700;
  font-size: 0.96rem;
  color: #fff6c7;
  letter-spacing: 0.02em;
}
.tts-badge {
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #7affea;
  padding: 3px 10px;
  border-radius: 999px;
  background: rgba(56, 245, 206, 0.16);
  border: 1px solid rgba(122, 255, 234, 0.55);
}
div[data-testid="stAudio"] {
  margin-top: -16px !important;
  background: linear-gradient(145deg, rgba(8, 30, 36, 0.88), rgba(22, 92, 98, 0.55)) !important;
  border: 1.5px solid rgba(255, 224, 125, 0.62) !important;
  border-top: 1px dashed rgba(255, 224, 125, 0.35) !important;
  border-radius: 0 0 22px 22px !important;
  padding: 10px 14px 14px !important;
  box-shadow:
    0 0 32px rgba(255, 212, 92, 0.22),
    inset 0 0 18px rgba(56, 245, 206, 0.09) !important;
}
div[data-testid="stAudio"] audio {
  width: 100% !important;
  border-radius: 14px !important;
  filter: drop-shadow(0 0 10px rgba(94, 255, 223, 0.25));
}

/* Luminous Result Card */
@keyframes glowPulse {
  0%, 100% { box-shadow: 0 0 28px rgba(56,245,206,0.18), 0 0 55px rgba(255,212,92,0.12); }
  50% { box-shadow: 0 0 38px rgba(255,212,92,0.28), 0 0 68px rgba(56,245,206,0.22); }
}
.result-card {
  position: relative;
  border-radius: 26px;
  padding: 30px 32px 26px;
  background: linear-gradient(145deg, rgba(255,255,255,0.14), rgba(28,112,115,0.28));
  backdrop-filter: blur(16px);
  border: 1.5px solid rgba(255, 224, 125, 0.55);
  animation: glowPulse 4.2s ease-in-out infinite;
  margin-bottom: 14px;
}
.eyebrow {
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #ffe07d;
}
.species-name {
  font-family: 'Fraunces', serif;
  font-size: clamp(2.8rem, 6vw, 4.4rem);
  font-weight: 800;
  line-height: 1.04;
  margin: 6px 0 12px;
  background: linear-gradient(90deg, #fffdf2, #ffe07d 55%, #69ffe2 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  filter: drop-shadow(0 0 18px rgba(255, 212, 92, 0.35));
}
.conf-pill {
  display: inline-flex;
  align-items: center;
  margin-top: 2px;
  padding: 8px 20px;
  border-radius: 999px;
  background: linear-gradient(90deg, rgba(56,245,206,0.28), rgba(66,186,255,0.22));
  border: 1px solid rgba(110, 255, 228, 0.78);
  box-shadow: 0 0 22px rgba(56, 245, 206, 0.38);
  color: #eafffa;
  font-weight: 700;
  font-size: 1.18rem;
  letter-spacing: 0.02em;
}
.about-box {
  margin-top: 16px;
  padding: 16px 20px;
  border-radius: 18px;
  background: rgba(6, 25, 31, 0.58);
  border: 1px solid rgba(120, 255, 228, 0.32);
  box-shadow: inset 0 0 22px rgba(56, 245, 206, 0.08);
  font-size: 1rem;
  line-height: 1.7;
  color: #f4fffc;
}

/* Glowing Image Frame */
[data-testid="stImage"] img {
  border-radius: 26px;
  border: 2px solid rgba(255, 224, 125, 0.65);
  box-shadow: 0 0 36px rgba(56, 245, 206, 0.25), 0 24px 55px rgba(0, 0, 0, 0.45);
  max-height: 510px;
  object-fit: cover;
  width: 100%;
}

/* Glowing Progress Bar */
div[data-testid="stProgress"] > div > div > div > div {
  background: linear-gradient(90deg, #38f5ce, #69d2ff, #ffe07d) !important;
  box-shadow: 0 0 16px rgba(94, 255, 223, 0.75);
}

/* Section Title */
.glow-heading {
  font-family: 'Fraunces', serif;
  font-size: 1.95rem;
  font-weight: 700;
  margin: 2.4rem 0 1rem;
  padding-bottom: 0.55rem;
  border-bottom: 1px solid rgba(120, 255, 228, 0.28);
  background: linear-gradient(90deg, #ffffff, #7affea, #ffe07d);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

div[data-testid="stFileUploader"] {
  background: rgba(255, 255, 255, 0.06);
  border: 1.5px dashed rgba(255, 224, 125, 0.6);
  border-radius: 18px;
  padding: 12px;
  box-shadow: 0 0 22px rgba(255, 212, 92, 0.12);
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
    fig.patch.set_facecolor("#092229")
    ax.set_facecolor("#0e323b")
    ax.set_title(title, color="#fff7d6", loc="left", fontweight="bold", fontsize=12, pad=10)
    ax.tick_params(colors="#b8f7eb", labelsize=9.5)
    ax.xaxis.label.set_color("#b8f7eb")
    ax.yaxis.label.set_color("#b8f7eb")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#38f5ce")
        ax.spines[spine].set_alpha(0.45)
    ax.grid(axis="x", color="#5effdf", linestyle=":", linewidth=0.7, alpha=0.25)
    ax.set_axisbelow(True)


def show(fig):
    fig.tight_layout(pad=1.2)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---- Glowing Header ----
st.markdown(f"""
<div class="hero">
  <div class="hero-chip">{ICON_PULSE} Aurora Acoustic AI</div>
  <h1 class="hero-title">Sound of the Wild</h1>
  <p class="hero-sub">Record or upload a call, and see the species light up in real time.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Put best_bird_model.pth in the same folder as app.py.")
    st.stop()

model, classes = load_model()

mic_tab, file_tab = st.tabs(["Live Mic", "Upload Audio"])
with mic_tab:
    st.markdown(f"""
    <div class="recorder-header">
      <div class="recorder-title">{ICON_MIC_GLOW}Studio Live Recorder</div>
      <div class="recorder-tag">{DURATION}s Target</div>
    </div>
    """, unsafe_allow_html=True)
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
label = classes[best]
conf = float(probs[best]) * 100

name, page, about = INFO.get(label, (label, label, "Wildlife species detected from audio."))
about += MORE.get(label, "")

left, right = st.columns([1, 1.08], gap="large")

with left:
    try:
        st.image(photo_for(label, page), use_container_width=True)
    except Exception:
        st.caption(f"Photo not available. Add images/{label}.jpg to show one.")

with right:
    st.markdown(f"""
    <div class="result-card">
      <div class="eyebrow">{ICON_SPARK_GLOW}Identified Species</div>
      <div class="species-name">{name}</div>
      <div class="conf-pill">{conf:.2f}% confidence</div>
      <div class="about-box">{about}</div>
    </div>
    """, unsafe_allow_html=True)

    st.progress(min(max(conf / 100, 0.0), 1.0))

    if conf < 60:
        st.warning("Low confidence. Try a clearer recording with less noise.")

    try:
        audio_bytes = speak(f"This is a {name}. Confidence {conf:.0f} percent. {about}")
        st.markdown(f"""
        <div class="tts-header">
          <div class="tts-title">{ICON_VOICE_GLOW}Auto Text-to-Speech Narration</div>
          <div class="tts-badge">Live Voice</div>
        </div>
        """, unsafe_allow_html=True)
        st.audio(audio_bytes, format="audio/mp3", autoplay=True)
    except Exception:
        st.caption("Voice is unavailable. Check your internet connection.")

st.markdown(f'<div class="glow-heading">{ICON_WAVE_BADGE}Sound Analysis</div>', unsafe_allow_html=True)

wave_col, mel_col = st.columns(2, gap="large")

fig, ax = plt.subplots(figsize=(6, 3.4))
librosa.display.waveshow(clip, sr=SR, ax=ax, color="#5effdf", linewidth=1.05)
style(fig, ax, "Captured Audio Waveform")
with wave_col:
    show(fig)

fig, ax = plt.subplots(figsize=(6, 3.4))
librosa.display.specshow(
    logmel, sr=SR, hop_length=HOP, x_axis="time", y_axis="mel", fmax=FMAX, cmap="inferno", ax=ax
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
    color=["#ffe07d" if i == best else "#27c7b8" for i in order],
    height=0.68,
)
ax.bar_label(bars, fmt="%.1f%%", color="#fff7d6", padding=6, fontsize=9.5, fontweight="bold")
ax.set_xlim(0, 115)
style(fig, ax, f"Confidence for All {len(classes)} Classes")
show(fig)
