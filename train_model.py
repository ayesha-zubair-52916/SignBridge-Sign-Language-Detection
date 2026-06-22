

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from collections import Counter
import pickle

# ----------------------------
# LOAD DATA
# ----------------------------
X = np.load("X.npy")
y = np.load("y.npy")

print("Class distribution:")
print(Counter(y))

# ----------------------------
# TRAIN TEST SPLIT
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------
# MODEL
# ----------------------------
model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# ----------------------------
# PREDICTION
# ----------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ----------------------------
# SAVE MODEL
# ----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved")