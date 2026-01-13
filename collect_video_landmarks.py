import os
import cv2
import numpy as np
import mediapipe as mp
import time

WORDS = [
    "hello", "yes", "no", "thankyou", "please",
    "help", "water", "food", "sorry", "goodmorning"
]

DATA_DIR = "data/sequences"
SEQUENCE_LENGTH = 30
SAMPLES_PER_WORD = 60
CAMERA_ID = 0
GAP_BETWEEN_SAMPLES = 10   # frames gap between each sample (optional)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def extract_two_hands_landmarks(results):
    left = [0.0] * 63
    right = [0.0] * 63

    if not results.multi_hand_landmarks or not results.multi_handedness:
        return np.array(left + right, dtype=np.float32)

    for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
        label = handedness.classification[0].label

        coords = []
        for lm in hand_landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])

        if label == "Left":
            left = coords
        else:
            right = coords

    return np.array(left + right, dtype=np.float32)

def make_dirs():
    # if sequences exists as FILE, remove it
    if os.path.exists(DATA_DIR) and not os.path.isdir(DATA_DIR):
        os.remove(DATA_DIR)

    os.makedirs(DATA_DIR, exist_ok=True)
    for w in WORDS:
        os.makedirs(os.path.join(DATA_DIR, w), exist_ok=True)

def collect_word_continuously(word):
    cap = cv2.VideoCapture(CAMERA_ID)

    existing = len(os.listdir(os.path.join(DATA_DIR, word)))
    start_index = existing

    print(f"\n🟡 Word: {word}")
    print("➡️ Press 'S' ONCE to start continuous capture")
    print("➡️ Press 'Q' to quit anytime")

    started = False
    sample_no = 0
    frame_buffer = []
    gap_counter = 0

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

        # UI text
        cv2.putText(frame, f"Word: {word}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if not started:
            cv2.putText(frame, "Press 'S' to START Continuous Capture", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        else:
            cv2.putText(frame, f"Sample: {sample_no}/{SAMPLES_PER_WORD}", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            cv2.putText(frame, f"Frames: {len(frame_buffer)}/{SEQUENCE_LENGTH}", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.imshow("Continuous Video Dataset Collection (2 Hands)", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return False  # stop program

        if key == ord("s") and not started:
            started = True
            print("✅ Continuous capture started...")

        if started:
            # optional small gap between samples
            if gap_counter > 0:
                gap_counter -= 1
                continue

            lm = extract_two_hands_landmarks(results)
            frame_buffer.append(lm)

            # once 30 frames collected -> save one sample
            if len(frame_buffer) == SEQUENCE_LENGTH:
                file_name = f"{word}_{start_index + sample_no + 1:03d}.npy"
                save_path = os.path.join(DATA_DIR, word, file_name)

                np.save(save_path, np.array(frame_buffer, dtype=np.float32))
                sample_no += 1

                print(f"✅ Saved Sample {sample_no}/{SAMPLES_PER_WORD}: {save_path}")

                frame_buffer = []
                gap_counter = GAP_BETWEEN_SAMPLES

                if sample_no >= SAMPLES_PER_WORD:
                    print(f"🎉 Completed {word}!")
                    break

    cap.release()
    cv2.destroyAllWindows()
    return True

def main():
    make_dirs()
    print("✅ Dataset folders ready!")

    for word in WORDS:
        ok = collect_word_continuously(word)
        if not ok:
            print("🛑 Stopped by user.")
            return

        time.sleep(1)

    print("\n🎉 All words captured successfully!")

if __name__ == "__main__":
    main()
