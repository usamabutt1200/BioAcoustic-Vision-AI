import os
import tempfile
import warnings
import requests
from io import BytesIO
from PIL import Image, ImageDraw
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import torch
import timm
from gtts import gTTS
import streamlit as st

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & PREMIUM GLASSMORPHISM STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="BioAcoustic Vision AI | Species Classifier",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top left, #0f172a 0%, #020617 100%);
        color: #f8fafc;
    }
    .hero-box {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(14, 165, 233, 0.10) 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        backdrop-filter: blur(12px);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        background: linear-gradient(90deg, #34d399, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin-top: 6px;
        margin-bottom: 14px;
    }
    .badge-row {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
    }
    .badge {
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.25);
        color: #e2e8f0;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .glass-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        margin-bottom: 16px;
    }
    .species-header {
        font-size: 1.65rem;
        font-weight: 700;
        color: #34d399;
        margin-bottom: 4px;
    }
    .confidence-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid #10b981;
        color: #6ee7b7;
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 0.9rem;
        font-weight: 700;
        margin-bottom: 12px;
    }
    .desc-text {
        color: #e2e8f0;
        font-size: 0.98rem;
        line-height: 1.6;
        margin-top: 12px;
        padding: 12px 14px;
        background: rgba(30, 41, 59, 0.65);
        border-left: 4px solid #10b981;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. SPECIES KNOWLEDGE BASE & CACHED MODEL LOADER
# -----------------------------------------------------------------------------
SPECIES_INFO = {
    "Bulbul": {
        "wiki_title": "Red-vented_bulbul",
        "desc": "The Bulbul is a melodious songbird native to South Asia, famous for its cheerful, lively calls and distinctive crest."
    },
    "Crow": {
        "wiki_title": "House_crow",
        "desc": "The House Crow is a highly intelligent and adaptable bird known for its loud cawing vocalizations and glossy black plumage."
    },
    "Duck": {
        "wiki_title": "Mallard",
        "desc": "Ducks are aquatic birds recognized by their broad bills, webbed feet, and characteristic resonant quacking sounds."
    },
    "Koyal": {
        "wiki_title": "Asian_koel",
        "desc": "The Asian Koel is a member of the cuckoo family, celebrated across South Asia for its iconic, rising 'kuoo-kuoo' song during spring and summer."
    },
    "Lion": {
        "wiki_title": "Lion",
        "desc": "The Lion is a majestic apex predator known as the King of the Jungle, capable of producing a thunderous roar heard up to 8 kilometers away."
    },
    "Peacock": {
        "wiki_title": "Indian_peafowl",
        "desc": "The Indian Peafowl (Peacock) is famous for its iridescent tail feathers and loud, trumpet-like calls echoing across forests and gardens."
    },
    "Pigeon": {
        "wiki_title": "Rock_dove",
        "desc": "The Pigeon is a widespread, gentle bird known for its soft, rolling 'cooing' calls and remarkable navigational instincts."
    },
    "Rooster": {
        "wiki_title": "Rooster",
        "desc": "The Rooster is an adult male chicken famous for its loud, unmistakable crowing call used to announce dawn and establish territory."
    },
    "Sparrow": {
        "wiki_title": "House_sparrow",
        "desc": "The House Sparrow is a small, energetic bird that thrives near human habitats, communicating through rapid, cheerful chirping notes."
    }
}

@st.cache_resource
def load_trained_model(model_path="best_bird_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    raw_classes = checkpoint["classes"]
    display_classes = ["Crow" if c == "Craw" else c for c in raw_classes]

    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(raw_classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, display_classes, device

@st.cache_data(show_spinner=False)
def get_species_photo_and_desc(species_name):
    info = SPECIES_INFO.get(species_name, {"wiki_title": species_name, "desc": f"Identified species: {species_name}."})
    title = info["wiki_title"]
    description = info["desc"]
    image = None
    headers = {"User-Agent": "BioAcousticVisionAI/4.0"}

    try:
        api_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
        resp = requests.get(api_url, headers=headers, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            if "extract" in data and len(data["extract"]) > 20:
                sentences = data["extract"].split(". ")
                description = ". ".join(sentences[:2]) + ("." if not sentences[0].endswith(".") else "")
            img_url = data.get("originalimage", {}).get("source") or data.get("thumbnail", {}).get("source")
            if img_url:
                img_resp = requests.get(img_url, headers=headers, timeout=5)
                if img_resp.status_code == 200:
                    image = Image.open(BytesIO(img_resp.content)).convert("RGB")
    except Exception:
        pass

    if image is None:
        image = Image.new("RGB", (640, 400), color=(30, 41, 59))
        draw = ImageDraw.Draw(image)
        draw.text((220, 185), f"Species: {species_name}", fill=(255, 255, 255))

    return image, description

def generate_voice_bytes(text_script):
    try:
        tts = gTTS(text=text_script, lang="en", slow=False)
        mp3_fp = BytesIO()
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        return mp3_fp.read()
    except Exception:
        return None

def build_diagnostic_figure(y, sr, probs, display_classes, confidence):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), dpi=110)
    fig.patch.set_facecolor("#0f172a")

    # 1. Waveform
    time_axis = np.linspace(0, len(y) / sr, num=len(y[::8]))
    axes[0].plot(time_axis, y[::8], color="#38bdf8", linewidth=0.9)
    axes[0].set_facecolor("#020617")
    axes[0].set_title("Captured Audio Waveform", fontsize=11, fontweight="bold", color="#f8fafc")
    axes[0].set_xlabel("Time (s)", fontsize=9)
    axes[0].set_ylabel("Amplitude", fontsize=9)

    # 2. Log-Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", fmax=8000, ax=axes[1], cmap="magma")
    axes[1].set_title("Log-Mel Frequency Spectrogram", fontsize=11, fontweight="bold", color="#f8fafc")
    axes[1].set_xlabel("Time (s)", fontsize=9)
    axes[1].set_ylabel("Frequency (Hz)", fontsize=9)

    # 3. Confidence Distribution
    sorted_idx = np.argsort(probs)[::-1]
    top_names = [display_classes[i] for i in sorted_idx]
    top_scores = [probs[i] * 100.0 for i in sorted_idx]
    colors = ["#10b981" if i == 0 else "#334155" for i in range(len(top_names))]

    axes[2].set_facecolor("#020617")
    bars = axes[2].barh(top_names[::-1], top_scores[::-1], color=colors[::-1])
    axes[2].set_title(f"Species Confidence ({confidence:.1f}%)", fontsize=11, fontweight="bold", color="#f8fafc")
    axes[2].set_xlabel("Confidence (%)", fontsize=9)
    axes[2].set_xlim(0, 115)
    for bar in bars:
        width = bar.get_width()
        axes[2].text(width + 1.5, bar.get_y() + bar.get_height() / 2, f"{width:.1f}%", va="center", fontsize=8.5, color="#f8fafc")

    plt.tight_layout()
    return fig

# -----------------------------------------------------------------------------
# 3. SIDEBAR & HEADER UI
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧬 System Architecture")
    st.info(
        "**Model:** EfficientNet-B0\n\n"
        "**Input:** 128-Band Log-Mel Spectrogram\n\n"
        "**Sample Rate:** 22,050 Hz (5.0s Window)\n\n"
        "**Validation Accuracy:** 95.73%"
    )
    st.markdown("### 🦜 Supported Species (9)")
    for sp in sorted(SPECIES_INFO.keys()):
        st.markdown(f"- **{sp}**")

st.markdown("""
<div class="hero-box">
    <h1 class="hero-title">🦅 BioAcoustic Vision AI</h1>
    <p class="hero-subtitle">Real-Time Wildlife & Avian Vocalization Classifier with Acoustic Signal Analytics & Spoken Insights</p>
    <div class="badge-row">
        <span class="badge">⚡ EfficientNet-B0 Deep Learning</span>
        <span class="badge">🎯 95.73% Validation Accuracy</span>
        <span class="badge">🎙️ Live Mic & Multi-Format Upload</span>
        <span class="badge">🔊 Auto-Voice Synthesis</span>
    </div>
</div>
""", unsafe_allow_html=True)

if not os.path.exists("best_bird_model.pth"):
    st.error("⚠️ `best_bird_model.pth` not found! Please place `best_bird_model.pth` in the same folder as `app.py`.")
    st.stop()

model, DISPLAY_CLASSES, device = load_trained_model("best_bird_model.pth")

# -----------------------------------------------------------------------------
# 4. MAIN INTERACTIVE WORKSPACE
# -----------------------------------------------------------------------------
col_left, col_right = st.columns([1, 1.15], gap="large")

with col_left:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🎙️ Acoustic Input Studio")
    input_mode = st.radio("Choose Input Method:", ["Live Microphone", "Upload Audio / Video File"], horizontal=True)

    audio_bytes = None
    file_suffix = ".wav"

    if input_mode == "Live Microphone":
        mic_audio = st.audio_input("Record live bird or wildlife sound (5+ seconds recommended)")
        if mic_audio is not None:
            audio_bytes = mic_audio.read()
            file_suffix = ".wav"
    else:
        uploaded_file = st.file_uploader(
            "Upload Audio or Video File (.mp3, .wav, .m4a, .mp4, .ogg)",
            type=["mp3", "wav", "m4a", "mp4", "ogg"]
        )
        if uploaded_file is not None:
            audio_bytes = uploaded_file.read()
            file_suffix = os.path.splitext(uploaded_file.name)[1] or ".wav"
            st.audio(audio_bytes)

    st.markdown('</div>', unsafe_allow_html=True)

if audio_bytes is not None:
    with st.spinner("🔍 Analyzing acoustic frequencies and classifying species..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name

        try:
            SAMPLE_RATE = 22050
            SAMPLES_PER_CLIP = int(SAMPLE_RATE * 5.0)

            y, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, duration=12.0)
            y_trimmed, _ = librosa.effects.trim(y, top_db=30)
            if len(y_trimmed) < int(0.5 * SAMPLE_RATE):
                y_trimmed = y

            if len(y_trimmed) < SAMPLES_PER_CLIP:
                y_input = np.pad(y_trimmed, (0, SAMPLES_PER_CLIP - len(y_trimmed)), mode="wrap")
            else:
                y_input = y_trimmed[:SAMPLES_PER_CLIP]

            mel_spec = librosa.feature.melspectrogram(y=y_input, sr=SAMPLE_RATE, n_mels=128, n_fft=2048, hop_length=512, fmax=8000)
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)
            mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
            spec_3ch = np.stack([mel_norm, mel_norm, mel_norm], axis=0).astype(np.float32)
            input_tensor = torch.tensor(spec_3ch).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(input_tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            pred_idx = int(np.argmax(probs))
            predicted_species = DISPLAY_CLASSES[pred_idx]
            confidence = float(probs[pred_idx] * 100.0)

            species_img, description = get_species_photo_and_desc(predicted_species)
            spoken_text = f"This sound belongs to a {predicted_species}, identified with {confidence:.0f} percent confidence. {description}"
            voice_data = generate_voice_bytes(spoken_text)
            diag_fig = build_diagnostic_figure(y_input, SAMPLE_RATE, probs, predicted_species, confidence)

            with col_right:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown(f'<div class="species-header">Identified Species: {predicted_species}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="confidence-pill">Confidence Score: {confidence:.2f}%</div>', unsafe_allow_html=True)
                st.image(species_img, use_container_width=True)
                st.markdown(f'<div class="desc-text"><strong>About {predicted_species}:</strong> {description}</div>', unsafe_allow_html=True)

                if voice_data:
                    st.markdown("#### 🔊 Spoken AI Voice Response")
                    st.audio(voice_data, format="audio/mp3", autoplay=True)
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("### 📊 Real-Time Acoustic Signal & Confidence Analytics")
            st.pyplot(diag_fig, use_container_width=True)

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
else:
    with col_right:
        st.markdown("""
        <div class="glass-card" style="text-align: center; padding: 60px 20px;">
            <h3 style="color: #94a3b8;">🎧 Ready to Listen</h3>
            <p style="color: #64748b;">Record live sound from your microphone or upload an audio/video clip on the left to view species photo, description, spoken voice response, and acoustic graphs.</p>
        </div>
        """, unsafe_allow_html=True)
