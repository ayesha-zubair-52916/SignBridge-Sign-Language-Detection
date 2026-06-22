


# import cv2
# import mediapipe as mp
# import numpy as np
# import pickle
# import time
# from collections import deque, Counter

# # ----------------------------
# # LOAD MODEL
# # ----------------------------
# model = pickle.load(open("model.pkl", "rb"))

# # ----------------------------
# # MEDIA PIPE
# # ----------------------------
# mp_hands = mp.solutions.hands
# hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
# mp_draw = mp.solutions.drawing_utils

# cap = cv2.VideoCapture(0)

# word = ""
# ----
# # SMOOTHING VARIABLES
# # ----------------------------
# buffer = deque(maxlen=20)
# prev_prediction = ""
# stable_count = 0

# # ----------------------------
# # SPACE TRACKING
# # ----------------------------
# no_hand_frames = 0

# # ----------------------------
# # DEBOUNCE CONTROL
# # ----------------------------
# last_added_time = 0
# last_char = ""


# # ----------------------------
# #  FORWARD CHAINING FUNCTION (NEW ADDITION)
# # ----------------------------
# def forward_chaining(pred_list):
#     """
#     Rule-based inference system
#     """

#     if len(pred_list) < 20:
#         return None

#     freq = Counter(pred_list)
#     pred, count = freq.most_common(1)[0]

#     # RULE 1: must dominate buffer
#     if count < 10:
#         return None

#     # RULE 2: must be stable enough
#     if count / len(pred_list) < 0.6:
#         return None

#     # RULE 3: reject noise
#     if pred == "" or pred is None:
#         return None

#     return pred


# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     frame = cv2.flip(frame, 1)
#     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

#     results = hands.process(rgb)

#     prediction = ""

#     # ----------------------------
#     # HAND DETECTED
#     # ----------------------------
#     if results.multi_hand_landmarks:

#         no_hand_frames = 0

#         for handLms in results.multi_hand_landmarks:

#             mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

#             base = handLms.landmark[0]
#             data = []

#             for lm in handLms.landmark:
#                 data.append(lm.x - base.x)
#                 data.append(lm.y - base.y)
#                 data.append(lm.z - base.z)

#             max_val = max([abs(x) for x in data])
#             if max_val != 0:
#                 data = [x / max_val for x in data]

#             pred = model.predict([data])[0]

#             buffer.append(pred)

#             # ----------------------------
#             #  FORWARD CHAINING APPLIED HERE
#             # ----------------------------
#             prediction = forward_chaining(list(buffer))

#     # ----------------------------
#     # NO HAND → SPACE LOGIC
#     # ----------------------------
#     else:
#         no_hand_frames += 1

#         if no_hand_frames > 20:
#             if len(word) > 0 and word[-1] != " ":
#                 word += " "
#                 print("SPACE ADDED")
#             no_hand_frames = 0

#     # ----------------------------
#     # STABILITY CHECK (UNCHANGED LOGIC)
#     # ----------------------------
#     stable = ""

#     if prediction == prev_prediction:
#         stable_count += 1
#     else:
#         stable_count = 0

#     prev_prediction = prediction

#     if stable_count >= 8:
#         stable = prediction
#         stable_count = 0

#     # ----------------------------
#     # WORD BUILDING (UNCHANGED CORE LOGIC)
#     # ----------------------------
#     if stable != "" and stable is not None:

#         print("Detected:", stable)

#         current_time = time.time()

#         if stable == "del":
#             word = word[:-1]

#         else:
#             if stable != last_char or (current_time - last_added_time) > 1.2:
#                 word += stable
#                 last_added_time = current_time
#                 last_char = stable

                
#     # ----------------------------
#     # DISPLAY
#     # ----------------------------
#     cv2.putText(frame, f"Pred: {prediction}", (10, 50),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

#     cv2.putText(frame, f"Word: {word}", (10, 100),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

#     cv2.imshow("Sign Language AI", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()










import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
from collections import deque, Counter

# ----------------------------
# LOAD MODEL
# ----------------------------
model = pickle.load(open("model.pkl", "rb"))

# ----------------------------
# MEDIA PIPE
# ----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

word = ""

# ----------------------------
# SMOOTHING VARIABLES
# ----------------------------
buffer = deque(maxlen=20)
prev_prediction = ""
stable_count = 0

# ----------------------------
# SPACE TRACKING
# ----------------------------
no_hand_frames = 0

# ----------------------------
# DEBOUNCE CONTROL
# ----------------------------
last_added_time = 0
last_char = ""


# ----------------------------
#  FORWARD CHAINING FUNCTION 
# ----------------------------
def forward_chaining(pred_list):
    """
    Rule-based inference system
    """

    if len(pred_list) < 20:
        return None

    freq = Counter(pred_list)
    pred, count = freq.most_common(1)[0]

    # RULE 1: must dominate buffer
    if count < 10:
        return None

    # RULE 2: must be stable enough
    if count / len(pred_list) < 0.6:
        return None

    # RULE 3: reject noise
    if pred == "" or pred is None:
        return None

    return pred


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    prediction = ""

    # ----------------------------
    # HAND DETECTED
    # ----------------------------
    if results.multi_hand_landmarks:

        no_hand_frames = 0

        for handLms in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            base = handLms.landmark[0]
            data = []

            for lm in handLms.landmark:
                data.append(lm.x - base.x)
                data.append(lm.y - base.y)
                data.append(lm.z - base.z)

            max_val = max([abs(x) for x in data])
            if max_val != 0:
                data = [x / max_val for x in data]

            pred = model.predict([data])[0]

            buffer.append(pred)

            # ----------------------------
            #  FORWARD CHAINING APPLIED HERE
            # ----------------------------
            prediction = forward_chaining(list(buffer))

    # ----------------------------
    # NO HAND → SPACE LOGIC
    # ----------------------------
    else:
        no_hand_frames += 1

        if no_hand_frames > 20:
            if len(word) > 0 and word[-1] != " ":
                word += " "
                print("SPACE ADDED")
            no_hand_frames = 0

    # ----------------------------
    # STABILITY CHECK (UNCHANGED LOGIC)
    # ----------------------------
    stable = ""

    if prediction == prev_prediction:
        stable_count += 1
    else:
        stable_count = 0

    prev_prediction = prediction

    if stable_count >= 8:
        stable = prediction
        stable_count = 0

    # ----------------------------
    # WORD BUILDING (UNCHANGED CORE LOGIC)
    # ----------------------------
    if stable != "" and stable is not None:

        print("Detected:", stable)

        current_time = time.time()

        if stable == "del":
            word = word[:-1]

        else:
            if stable != last_char or (current_time - last_added_time) > 1.2:
                word += stable
                last_added_time = current_time
                last_char = stable

                
    # ----------------------------
    # DISPLAY
    # ----------------------------
    cv2.putText(frame, f"Pred: {prediction}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"Word: {word}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Sign Language AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()




