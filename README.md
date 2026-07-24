**Emotion Detection using LSTM**

A deep learning project that detects human emotions from speech audio using an LSTM (Long Short-Term Memory) neural network.

Overview
This project trains an LSTM model on speech audio to classify emotions such as happy, sad, angry, calm, etc.

🗂️ Project Structure
dataset/ # Dataset (not included, see below)
├── emotion_lstm_model.h5 # Trained LSTM model
├── label_encoder.pkl # Label encoder for emotion classes
├── main.py # Train the model
├── predict.py # Predict emotion on new audio
├── requirements.txt # Dependencies
└── README.md

## ⚙️ Requirements
- Python 3.x
- TensorFlow / Keras
- NumPy, Pandas, Scikit-learn, Librosa

```bash
pip install -r requirements.txt
```

## 🚀 How to Run
```bash
git clone https://github.com/your-username/emotion-detection-lstm.git
cd emotion-detection-lstm
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
python predict.py
```

## 🧠 Model
- **Type:** LSTM (Long Short-Term Memory)
- **Files:** `emotion_lstm_model.h5`, `label_encoder.pkl`

## 📊 Dataset
Uses the **RAVDESS Emotional Speech Audio** dataset (not included due to size).

🔗 [Download from Kaggle](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)

After downloading, place it inside the `dataset/` folder.

## ✨ Future Improvements
- Add more emotion categories
- Improve accuracy with a larger dataset
- Deploy as a web app / API
