🌿 Sound of the Wild - Bioacoustic Vision AI

Sound of the Wild is an AI-powered bioacoustic species identification web application built with Streamlit, PyTorch, and EfficientNet-B0. Trained on a custom-curated wildlife audio dataset, the model achieves 95.73% validation accuracy (0.9986 Macro AUC) across 9 wildlife species, converting animal and bird recordings into visual Mel-Spectrograms, displaying rich ecological profiles, and providing automated voice narration.
🔗 Live Web App: https://bioacoustic-vision-ai-fl2xsyvcgvpete4a66m28a.streamlit.app/

🚀 Key Features

• High-Accuracy Classification (95.73%): Powered by a custom-trained EfficientNet-B0 Convolutional Neural Network (timm + PyTorch) with a 0.9986 Macro ROC-AUC score and 97.8% mean prediction confidence.
• Multi-Format Audio Support: Seamlessly upload .WAV, .MP3, .OGG, and .FLAC recordings through an interactive drag-and-drop web interface.
• Smart Audio Preprocessing: Automatically converts audio to mono (22,050 Hz), trims leading/trailing silence (top_db=30), and standardizes clips into a 5-second window before inference.
• 9-Class Custom Wildlife Recognition: Specifically trained on a custom dataset covering 8 bird species and 1 mammal.
• Rich Species Profiles & Live Voice (gTTS): Displays a high-resolution species card with ecological details and automatically narrates the result using Google Text-to-Speech (gTTS).

📈 Model Performance & Evaluation

Evaluated on an unseen validation split of 117 audio clips (112 correct predictions, 5 misclassified) across all 9 wildlife classes, the EfficientNet-B0 model achieved:
• Overall Accuracy: 95.73%
• Macro ROC-AUC Score: 0.9986
• Mean Correct Prediction Confidence: 97.8%
• Perfect Class Separation (1.000 AUC & 100% Recall): Bulbul (100% Recall, 0.999 AUC), Duck, Lion, Pigeon, and Rooster.

📊 Evaluation Dashboard


🐾 Supported Species & Validation Metrics (9 Classes)


#	Species Name	Category	Validation Recall	ROC-AUC
1
	Bulbul	Bird (Songbird)	100%	0.999
2
	Crow	Bird	86%	0.997
3
	Duck	Bird (Waterfowl)	100%	1.000
4
	Koyal	Bird (Cuckoo)	94%	0.997
5
	Lion	Mammal (Big Cat)	100%	1.000
6
	Peacock	Bird (Peafowl)	83%	0.999
7
	Pigeon	Bird	100%	1.000
8
	Rooster	Bird (Fowl)	100%	1.000
9
	Sparrow	Bird	94%	0.995

🐾 Supported Species & Validation Metrics (9 Classes)Export to Sheets

🧠 How It Works (System Pipeline)

1. Audio Loading & Cleaning: Uploaded audio is loaded via Librosa at a 22,050 Hz sample rate, converted to mono, checked for minimum signal energy, and trimmed of silence (top_db=30).
2. Spectrogram Transformation: The standardized 5-second audio clip is transformed into a 2D frequency-time visual representation (Mel-Spectrogram) using Librosa and Matplotlib.
3. Deep Learning Inference: The EfficientNet-B0 model (best_bird_model.pth) evaluates the spectrogram image and outputs the predicted species along with its softmax confidence score.
4. Visual & Audio Output: Streamlit renders the species profile card and triggers gTTS to speak the identification aloud.

🛠️ Tech Stack

• Frontend & Deployment: Streamlit
• Deep Learning: PyTorch (torch), PyTorch Image Models (timm — efficientnet_b0)
• Audio Processing: Librosa, SoundFile, NumPy
• Visualization & Imaging: Matplotlib, Pillow (PIL)
• Text-to-Speech: gTTS (Google Text-to-Speech)

💻 Installation & Local Setup

1. Clone the repository:bash
git clone https://github.com/usamabutt1200/BioAcoustic-Vision-AI.git
cd BioAcoustic-Vision-AI
Use code with caution.
2. Install system dependencies (Linux/Streamlit Cloud):
Ensure audio system packages listed in packages.txt (such as libsndfile1 / ffmpeg) are installed.
3. Install Python packages:bash
pip install -r requirements.txt

4. Run the application:bash
streamlit run app.py

👨‍💻 Author
Usama Butt
• GitHub: @usamabutt1200
• Live App: https://bioacoustic-vision-ai-fl2xsyvcgvpete4a66m28a.streamlit.app/
