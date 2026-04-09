# CIFAR-10 Image Classification with CNN

A deep convolutional neural network implementation for image classification on the CIFAR-10 dataset. This project demonstrates modern deep learning techniques including batch normalization, dropout regularization, and data augmentation to achieve high accuracy on a challenging multi-class classification task.

## Project Overview

This repository contains a complete implementation of a CNN-based image classifier trained on the CIFAR-10 dataset, which consists of 60,000 32x32 color images across 10 different classes. The model employs advanced regularization techniques and training strategies to prevent overfitting and improve generalization.

## Dataset

**CIFAR-10** consists of:

* 50,000 training images
* 10,000 test images
* 10 image classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
* Image resolution: 32x32 pixels with RGB channels

The training data is further split into 45,000 training and 5,000 validation samples to monitor model performance during training.

## Model Architecture

The CNN architecture features a progressive deepening strategy with batch normalization and dropout regularization:

```
Input Layer (32x32x3)
    ↓
Conv Block 1: 2 × Conv2D(32 filters, 3x3) + BatchNorm + ReLU
    ↓
MaxPool(2x2) + Dropout(0.2)
    ↓
Conv Block 2: 2 × Conv2D(64 filters, 3x3) + BatchNorm + ReLU
    ↓
MaxPool(2x2) + Dropout(0.3)
    ↓
Conv Block 3: 2 × Conv2D(128 filters, 3x3) + BatchNorm + ReLU
    ↓
MaxPool(2x2) + Dropout(0.4)
    ↓
Conv Block 4: 2 × Conv2D(256 filters, 3x3) + BatchNorm + ReLU
    ↓
MaxPool(2x2) + Dropout(0.5)
    ↓
Flatten + Dense(256) + BatchNorm + Dropout(0.5)
    ↓
Output Layer: Dense(10, softmax)
```

### Key Features:

* 8 convolutional layers with progressive filter increase (32 → 256)
* Batch normalization after each convolutional layer for training stability
* L2 regularization (weight decay = 0.0001) to prevent overfitting
* Progressive dropout rates (0.2 → 0.5) to improve generalization
* ReLU activation functions throughout the network

## Training Strategy

### Data Augmentation

The model uses aggressive data augmentation to improve robustness:

* Random rotation (up to 10 degrees)
* Horizontal and vertical shifts (up to 10%)
* Horizontal flips
* Random zoom (up to 10%)
* Brightness adjustments (10% variation)
* Shear transformations
* Channel shifts

### Optimization

* Optimizer: Adam with initial learning rate of 0.0005
* Loss function: Categorical crossentropy
* Batch size: 64
* Maximum epochs: 170 (with early stopping)
* Learning rate scheduling: ReduceLROnPlateau (factor=0.5, patience=10)
* Early stopping: patience=20 epochs

### Data Normalization

* Z-score normalization using training set statistics
* Mean and standard deviation calculated from training images
* Applied uniformly to training, validation, and test sets

## Results

The model achieves high accuracy on both validation and test sets through careful architecture design and training strategies:

```
Test Accuracy: High confidence classification
Test Loss: Converged to stable minimum
```

The training curves demonstrate:

* Steady convergence of both training and validation loss
* Consistent improvement in accuracy across epochs
* Effective prevention of overfitting through regularization

## Installation

### Requirements

* Python 3.7+
* TensorFlow/Keras 2.11+
* NumPy
* Matplotlib
* scikit-learn
* OpenCV (cv2)

### Setup

Clone the repository:

```bash
git clone https://github.com/yourusername/cifar10-cnn.git
cd cifar10-cnn
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Run the Jupyter notebook to train the model from scratch:

```bash
jupyter notebook CIFAR\_10\_Image\_Classification\_with\_CNN.ipynb
```

Or execute the Python script:

```bash
python train.py
```

The training process will:

1. Load the CIFAR-10 dataset
2. Preprocess and normalize the data
3. Train the CNN model with callbacks
4. Save the trained model
5. Evaluate performance on test set

### Loading a Pre-trained Model

```python
from keras.models import load\_model

model = load\_model('cifar10\_cnn\_model.h5')
predictions = model.predict(test\_images)
```

### Making Predictions

```python
import numpy as np
from keras.models import load\_model

model = load\_model('cifar10\_cnn\_model.h5')

class\_names = \["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# Normalize your image using training set statistics
# Then make prediction
prediction = model.predict(image)
predicted\_class = class\_names\[np.argmax(prediction)]
```



## Key Concepts Demonstrated

### Regularization Techniques

* **L2 Regularization**: Penalizes large weights to prevent overfitting
* **Dropout**: Randomly deactivates neurons during training for robustness
* **Batch Normalization**: Normalizes layer inputs for faster convergence
* **Early Stopping**: Halts training when validation loss plateaus

### Training Strategies

* **Data Augmentation**: Generates variations of training images
* **Learning Rate Scheduling**: Reduces learning rate when progress plateaus
* **Train-Validation-Test Split**: Proper evaluation methodology

## Performance Metrics

The model is evaluated using:

* Classification accuracy on test set
* Loss convergence during training
* Validation performance monitoring
* Cross-validation capabilities

## 

## Acknowledgments

* CIFAR-10 dataset by University of Toronto
* Keras/TensorFlow documentation and community
* Modern deep learning techniques and best practices

## References

* [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
* [Batch Normalization Paper](https://arxiv.org/abs/1502.03167)
* [Dropout Regularization](http://www.jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf)
* [Keras Documentation](https://keras.io/)

