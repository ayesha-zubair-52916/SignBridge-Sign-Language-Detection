import cv2
import mediapipe as mp
import numpy as np
import pickle

# ----------------------------
# Load model
# ----------------------------
model = pickle.load(open("word_model.pkl", "rb"))

# ----------------------------
# MediaPipe
# ----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# ----------------------------
# Sentence builder (Forward chaining logic)
# ----------------------------
sentence = ""

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    prediction = ""

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            data = []
            for lm in handLms.landmark:
                data.extend([lm.x, lm.y, lm.z])

            pred = model.predict([data])[0]
            prediction = pred

            # ----------------------------
            # Forward Chaining Logic
            # ----------------------------
            if prediction == "YES":
                sentence += "YES "

            elif prediction == "NO":
                sentence += "NO "

            elif prediction == "HELLO":
                sentence += "HELLO "

    cv2.putText(frame, f"Pred: {prediction}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Sentence: {sentence}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Sign Language AI", frame)

    key = cv2.waitKey(1)

    # clear sentence
    if key == ord('c'):
        sentence = ""

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()