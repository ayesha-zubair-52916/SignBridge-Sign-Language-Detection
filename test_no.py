import numpy as np
import pickle

model = pickle.load(open("word_model.pkl", "rb"))

X = np.load("X_words.npy")
y = np.load("y_words.npy")

# find NO samples
for i in range(len(y)):
    if y[i] == "NO":
        print("Testing NO sample...")

        pred = model.predict([X[i]])
        print("Actual: NO | Predicted:", pred[0])
        break