import cv2
import numpy as np
import mediapipe as mp
import pickle
import time
from tensorflow.keras.models import load_model

MODEL_PATH = "sign_lstm_model.h5"
LABELS_PATH = "label_encoder.pkl"

SEQUENCE_LENGTH = 30
CAMERA_ID = 0
CONF_THRESHOLD = 0.75  # you can tune 0.70-0.85

# ---------------------------
# Load model + label encoder
# ---------------------------
model = load_model(MODEL_PATH)

with open(LABELS_PATH, "rb") as f:
    le = pickle.load(f)

# ---------------------------
# MediaPipe init
# ---------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def extract_two_hands_landmarks(results):
    """
    Returns 126 values: [Left(63), Right(63)]
    If a hand is missing fills with zeros
    """
    left = [0.0] * 63
    right = [0.0] * 63

    if not results.multi_hand_landmarks or not results.multi_handedness:
        return np.array(left + right, dtype=np.float32)

    for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
        label = handedness.classification[0].label  # "Left"/"Right"

        coords = []
        for lm in hand_landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])

        if label == "Left":
            left = coords
        else:
            right = coords

    return np.array(left + right, dtype=np.float32)

def main():
    cap = cv2.VideoCapture(CAMERA_ID)

    sequence = []
    last_prediction = ""
    last_conf = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        # draw hands
        if results.multi_hand_landmarks:
            for h in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, h, mp_hands.HAND_CONNECTIONS)

        # extract landmarks
        lm = extract_two_hands_landmarks(results)
        sequence.append(lm)

        # keep only last 30
        if len(sequence) > SEQUENCE_LENGTH:
            sequence = sequence[-SEQUENCE_LENGTH:]

        # predict
        if len(sequence) == SEQUENCE_LENGTH:
            x = np.expand_dims(sequence, axis=0)  # (1, 30, 126)
            pred = model.predict(x, verbose=0)[0]

            idx = np.argmax(pred)
            conf = float(pred[idx])

            if conf >= CONF_THRESHOLD:
                last_prediction = le.inverse_transform([idx])[0]
                last_conf = conf

        # UI
        cv2.putText(frame, f"Prediction: {last_prediction}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.putText(frame, f"Confidence: {last_conf:.2f}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)

        cv2.putText(frame, "Press Q to Quit", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("Real-time Sign Detection (2 Hands + LSTM)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
