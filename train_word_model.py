import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# ----------------------------
# Load dataset
# ----------------------------
X = np.load("X_words.npy")
y = np.load("y_words.npy")

print("Dataset loaded")
print("Samples:", len(X))
print("Classes:", set(y))

# ----------------------------
# Train-test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# Model
# ----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ----------------------------
# Prediction
# ----------------------------
y_pred = model.predict(X_test)

# ----------------------------
# Evaluation
# ----------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ----------------------------
# Save model
# ----------------------------
with open("word_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✔ Model saved as word_model.pkl")