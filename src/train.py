import argparse
import os
import joblib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

def load_mnist():
    print("Downloading MNIST (first run may take 1–2 minutes)...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X = mnist['data'].astype('float32')
    y = mnist['target'].astype('int64')
    return X, y

def main(sample=None, max_iter=80):
    os.makedirs("models", exist_ok=True)

    X, y = load_mnist()

    # Optional: use subset for faster prototyping
    if sample is not None and 0 < sample < X.shape[0]:
        print(f"Using only {sample} samples out of {X.shape[0]}")
        rng = np.random.RandomState(42)
        idx = rng.choice(np.arange(X.shape[0]), size=sample, replace=False)
        X, y = X[idx], y[idx]

    # Normalize pixels to [0,1]
    X = X / 255.0

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=10000, random_state=42, stratify=y
    )

    print("Training improved MLPClassifier...")
    model = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),  # Deeper network
        activation='relu',
        solver='adam',
        batch_size=256,  # Larger batch size
        learning_rate_init=0.0005,  # Lower learning rate for better convergence
        max_iter=max_iter,
        early_stopping=False,  # Disable early stopping to ensure max_iter is reached
        n_iter_no_change=max_iter + 1,  # Set higher than max_iter to prevent early stopping
        alpha=0.0001,  # L2 regularization
        verbose=True,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print("Validation classification report:")
    print(classification_report(y_test, y_pred))

    # Save
    joblib.dump(model, "models\\mnist_mlp.pkl")
    np.savez_compressed("models\\test_data.npz", X_test=X_test, y_test=y_test)
    print("✅ Saved model to models/mnist_mlp.pkl and test data to models/test_data.npz")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="Optional: train on subset (for speed).")
    parser.add_argument("--max-iter", type=int, default=80,
                        help="Number of training iterations (--max-iter).")
    args = parser.parse_args()
    main(sample=args.sample, max_iter=args.max_iter)