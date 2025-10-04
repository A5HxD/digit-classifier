import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    print("Loading model and test data...")
    model = joblib.load("models/mnist_mlp.pkl")
    arr = np.load("models/test_data.npz")
    X_test = arr["X_test"]
    y_test = arr["y_test"]

    print("Predicting on test set...")
    y_pred = model.predict(X_test)

    print("Classification report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("MNIST Confusion Matrix")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()