import argparse
import joblib
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def load_model_and_test():
    model = joblib.load("models/mnist_mlp.pkl")
    data = np.load("models/test_data.npz")
    return model, data["X_test"], data["y_test"]

def preprocess_image(path):
    # load image, convert to grayscale, resize 28x28, invert if needed, normalize
    img = Image.open(path).convert("L").resize((28,28), Image.ANTIALIAS)
    arr = np.array(img).astype("float32")
    # If background is white and digit dark, invert to match MNIST (background 0)
    if arr.mean() > 127:
        arr = 255 - arr
    arr = arr / 255.0
    flat = arr.reshape(1, -1)
    return flat, arr

def main(index=None, image=None):
    model, X_test, y_test = load_model_and_test()
    if image:
        x, imgarr = preprocess_image(image)
        pred = model.predict(x)[0]
        proba = model.predict_proba(x)[0]
        print(f"Predicted: {pred}, probabilities: {proba}")
        plt.imshow(imgarr, cmap="gray")
        plt.title(f"Predicted: {pred}")
        plt.axis("off")
        plt.show()
    else:
        if index is None:
            index = 0
        x = X_test[index].reshape(1, -1)
        pred = model.predict(x)[0]
        proba = model.predict_proba(x)[0]
        print(f"Test sample index {index} -> True: {y_test[index]}, Predicted: {pred}, Prob: {proba.max():.4f}")
        plt.imshow(X_test[index].reshape(28,28), cmap="gray")
        plt.title(f"True: {y_test[index]} Pred: {pred}")
        plt.axis("off")
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, help="Index in saved test set", default=None)
    parser.add_argument("--image", type=str, help="Path to an image file to predict", default=None)
    args = parser.parse_args()
    main(index=args.index, image=args.image)