import os
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

DATA_DIR = "data/sequences"
MODEL_PATH = "sign_lstm_model.h5"
LABELS_PATH = "label_encoder.pkl"
SEQUENCE_LENGTH = 30

def load_data():
    X, y = [], []

    words = sorted(os.listdir(DATA_DIR))
    for word in words:
        word_path = os.path.join(DATA_DIR, word)
        if not os.path.isdir(word_path):
            continue

        for file in os.listdir(word_path):
            if file.endswith(".npy"):
                path = os.path.join(word_path, file)
                seq = np.load(path)  # (30, 126)

                if seq.shape[0] == SEQUENCE_LENGTH:
                    X.append(seq)
                    y.append(word)

    return np.array(X, dtype=np.float32), np.array(y)

def build_model(num_classes):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(SEQUENCE_LENGTH, 126)),
        Dropout(0.3),
        LSTM(128),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def main():
    print("📥 Loading dataset...")
    X, y = load_data()

    print("✅ Loaded samples:", len(X))
    print("✅ X shape:", X.shape)  # (samples, 30, 126)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_cat = to_categorical(y_encoded)

    with open(LABELS_PATH, "wb") as f:
        pickle.dump(le, f)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print("🧠 Building model...")
    model = build_model(num_classes=y_cat.shape[1])

    early_stop = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

    print("🚀 Training model...")
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=16,
        callbacks=[early_stop]
    )

    print("💾 Saving model...")
    model.save(MODEL_PATH)
    print("✅ Saved model:", MODEL_PATH)
    print("✅ Saved label encoder:", LABELS_PATH)

    loss, acc = model.evaluate(X_test, y_test)
    print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")

if __name__ == "__main__":
    main()
