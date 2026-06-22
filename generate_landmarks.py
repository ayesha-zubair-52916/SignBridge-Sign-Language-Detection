


import cv2
import mediapipe as mp
import numpy as np
import os
from tqdm import tqdm

# ----------------------------
# MediaPipe setup
# ----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.2
)

# ----------------------------
# Dataset path handling
# ----------------------------
dataset_root = "dataset/asl_alphabet_train"

subfolders = os.listdir(dataset_root)

if len(subfolders) == 1 and os.path.isdir(os.path.join(dataset_root, subfolders[0])):
    dataset_path = os.path.join(dataset_root, subfolders[0])
else:
    dataset_path = dataset_root

print("Using dataset path:", dataset_path)

# ----------------------------
# DATA STORAGE
# ----------------------------
X = []
y = []

total_images = 0
skipped_images = 0
processed_images = 0

# ----------------------------
# LOOP THROUGH CLASSES
# ----------------------------
for label in os.listdir(dataset_path):

    label_path = os.path.join(dataset_path, label)

    if not os.path.isdir(label_path):
        continue

    print("\nProcessing class:", label)

    images = os.listdir(label_path)

    for img_name in tqdm(images):   # ✅ FIXED: use ALL images

        total_images += 1

        img_path = os.path.join(label_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            skipped_images += 1
            continue

        # resize image
        img = cv2.resize(img, (640, 640))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.process(img_rgb)

        if not results.multi_hand_landmarks:
            skipped_images += 1
            continue

        for handLms in results.multi_hand_landmarks:

            base = handLms.landmark[0]
            data = []

            for lm in handLms.landmark:
                data.append(lm.x - base.x)
                data.append(lm.y - base.y)
                data.append(lm.z - base.z)

            # normalize
            max_val = max([abs(x) for x in data])
            if max_val != 0:
                data = [x / max_val for x in data]

            X.append(data)
            y.append(label)
            processed_images += 1

# ----------------------------
# SAVE DATA
# ----------------------------
print("\n========================")
print("TOTAL IMAGES SCANNED:", total_images)
print("PROCESSED (USED):", processed_images)
print("SKIPPED:", skipped_images)
print("FINAL SAMPLES:", len(X))
print("========================\n")

np.save("X.npy", np.array(X))
np.save("y.npy", np.array(y))

print("DONE - Dataset saved successfully")