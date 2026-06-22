import cv2
import mediapipe as mp
import numpy as np
import os

# ----------------------------
# Load existing dataset (IMPORTANT FIX)
# ----------------------------
if os.path.exists("X_words.npy") and os.path.exists("y_words.npy"):
    X = list(np.load("X_words.npy", allow_pickle=True))
    y = list(np.load("y_words.npy", allow_pickle=True))
    print("Existing dataset loaded")
else:
    X = []
    y = []
    print("New dataset started")

# ----------------------------
# MediaPipe setup
# ----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# ----------------------------
# WORD LABELS
# ----------------------------
labels = ["YES", "NO", "HELLO"]

print("\nWORD LABELS:", labels)

label = input("\n👉 Enter word label: ").strip().upper()

if label not in labels:
    print("❌ Invalid label!")
    exit()

print("\nINSTRUCTIONS:")
print("- Show gesture clearly")
print("- Press 'S' to save sample")
print("- Press 'Q' to quit")

count = 0

# ----------------------------
# Webcam
# ----------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, f"Label: {label}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Samples: {count}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("WORD DATA COLLECTOR", frame)

    key = cv2.waitKey(1)

    # ----------------------------
    # SAVE SAMPLE
    # ----------------------------
    if key == ord('s') and results.multi_hand_landmarks:

        for handLms in results.multi_hand_landmarks:
            data = []

            for lm in handLms.landmark:
                data.extend([lm.x, lm.y, lm.z])

            X.append(data)
            y.append(label)

            count += 1
            print(f"Saved {label}: {count}")

    # ----------------------------
    # EXIT
    # ----------------------------
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ----------------------------
# SAVE UPDATED DATASET (APPEND FIX)
# ----------------------------
np.save("X_words.npy", np.array(X))
np.save("y_words.npy", np.array(y))

print("\nDONE ✔ Dataset updated!")
print("Total samples:", len(X))
print("Classes:", set(y))