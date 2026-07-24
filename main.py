import os
import numpy as np
import pandas as pd
import librosa
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ---------- STEP 1: Load dataset paths + labels ----------

dataset_path = "dataset/emotion-dataset"

emotion_map = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}

data = []
for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith('.wav'):
            parts = file.split('-')
            emotion_code = parts[2]
            emotion = emotion_map.get(emotion_code)
            filepath = os.path.join(root, file)
            data.append([filepath, emotion])

df = pd.DataFrame(data, columns=['path', 'emotion'])
print("Total files found:", df.shape[0])

# ---------- STEP 2: Extract MFCC features from each audio file ----------

def extract_mfcc(file_path, max_pad_len=174):
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast', duration=3, sr=22050, offset=0.5)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    
    # Sabhi audio files ka same length banane ke liye padding/truncating
    if mfcc.shape[1] < max_pad_len:
        pad_width = max_pad_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_pad_len]
    
    return mfcc

print("Extracting MFCC features... isme thoda time lagega")

features = []
labels = []

for index, row in df.iterrows():
    try:
        mfcc = extract_mfcc(row['path'])
        features.append(mfcc)
        labels.append(row['emotion'])
    except Exception as e:
        print(f"Error processing {row['path']}: {e}")
    
    if index % 200 == 0:
        print(f"Processed {index}/{len(df)} files")

print("Feature extraction complete!")

X = np.array(features)
y = np.array(labels)

print("X shape:", X.shape)  # (samples, 40, 174)
print("y shape:", y.shape)

# ---------- STEP 3: Encode labels ----------

le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)

print("Classes:", le.classes_)

# ---------- STEP 4: Train-test split ----------

X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42
)

# LSTM ko input shape (timesteps, features) chahiye, so transpose karo
X_train = np.transpose(X_train, (0, 2, 1))
X_test = np.transpose(X_test, (0, 2, 1))

print("X_train shape:", X_train.shape)  # (samples, 174, 40)

# ---------- STEP 5: Build LSTM model ----------

model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.3),
    LSTM(64),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(y_categorical.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ---------- STEP 6: Train model ----------

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop]
)

# ---------- STEP 7: Evaluate + Save ----------

test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {test_acc*100:.2f}%")

model.save("emotion_lstm_model.h5")
print("Model saved as emotion_lstm_model.h5")

import pickle
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("Label encoder saved!")