import numpy as np

X = np.load("X_words.npy")
y = np.load("y_words.npy")

print("Total samples:", len(X))
print("Classes:", set(y))