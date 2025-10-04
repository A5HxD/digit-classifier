# MNIST Digit Classifier

A machine learning project that classifies handwritten digits using a neural network trained on the MNIST dataset.

## Features

- **Training**: Train a multi-layer perceptron (MLP) classifier on MNIST data
- **Prediction**: Predict digits from images or test samples
- **Web Interface**: Interactive Streamlit dashboard for drawing and classifying digits
- **Evaluation**: Comprehensive model performance analysis

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python src/train.py --max-iter 100
```

### 3. Run the Web Dashboard
```bash
streamlit run app.py
```

### 4. Test Predictions
```bash
# Test with saved test samples
python src/predict.py --index 0

# Test with your own image
python src/predict.py --image "path/to/your/image.png"
```

## Project Structure

```
digit-classifier/
├── src/
│   ├── train.py      # Model training script
│   ├── predict.py    # Prediction script
│   └── evaluate.py   # Model evaluation
├── models/           # Saved models and test data
├── app.py           # Streamlit web dashboard
├── requirements.txt # Python dependencies
└── README.md        # This file
```

## Usage

### Training
- `--max-iter`: Number of training iterations (default: 80)
- `--sample`: Use subset of data for faster training

### Prediction
- `--index`: Test sample index from saved test set
- `--image`: Path to image file for prediction

### Web Dashboard
- Draw digits on the canvas
- View test samples with predictions
- See confidence scores and top predictions

## Model Performance

The model achieves **98% accuracy** on the MNIST test set with the following architecture:
- **Architecture**: 3-layer MLP (512 → 256 → 128 neurons)
- **Activation**: ReLU
- **Optimizer**: Adam
- **Regularization**: L2 (alpha=0.0001)

## Requirements

- Python 3.7+
- scikit-learn
- numpy
- matplotlib
- pillow
- streamlit
- joblib

## License

This project is open source and available under the MIT License.
