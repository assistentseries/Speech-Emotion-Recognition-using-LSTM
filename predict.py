import numpy as np
import librosa
import pickle
from tensorflow.keras.models import load_model

# ---------- Load the saved model and label encoder ----------
model = load_model("emotion_lstm_model.h5")

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# ---------- MFCC extraction function (same as used during training) ----------
def extract_mfcc(file_path, max_pad_len=174):
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast', duration=3, sr=22050, offset=0.5)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    
    # Pad or truncate so every file has the same length
    if mfcc.shape[1] < max_pad_len:
        pad_width = max_pad_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_pad_len]
    
    return mfcc

# ---------- Put the path of the audio file you want to test ----------
test_file = "dataset/emotion-dataset/Actor_02/03-01-02-01-02-01-02.wav"  # change this to your actual file path

# ---------- Extract features and run prediction ----------
mfcc = extract_mfcc(test_file)
mfcc = mfcc.T  # reshape to (174, 40), same format used in training
mfcc = np.expand_dims(mfcc, axis=0)  # add batch dimension -> (1, 174, 40)

prediction = model.predict(mfcc)
predicted_index = np.argmax(prediction)
predicted_emotion = le.inverse_transform([predicted_index])[0]

print("Predicted Emotion:", predicted_emotion)
print("Confidence scores:", prediction)