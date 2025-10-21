# Simple CNN Implementation

This repository contains a simple Convolutional Neural Network (CNN) implementation using PyTorch.

## Files

- **simple_cnn.py**: Contains the SimpleCNN model architecture
- **test_cnn.py**: Training and testing script for the CNN
- **requirements.txt**: Python dependencies

## Model Architecture

The SimpleCNN consists of:
- 3 Convolutional layers (32, 64, 128 filters)
- Batch Normalization after each conv layer
- MaxPooling layers
- 2 Fully connected layers
- Dropout for regularization

Input: 32x32 RGB images
Output: 10 classes (configured for CIFAR-10)

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Quick Test

Test the model architecture:

```bash
python simple_cnn.py
```

### Train and Test on CIFAR-10

Run the full training and testing pipeline:

```bash
python test_cnn.py
```

This will:
1. Download the CIFAR-10 dataset automatically
2. Train the model for 5 epochs
3. Test the model and display accuracy
4. Save the trained model as `simple_cnn_model.pth`

### Customize the Model

You can modify the SimpleCNN class in `simple_cnn.py`:

```python
from simple_cnn import SimpleCNN

# For different number of classes
model = SimpleCNN(num_classes=100, input_channels=3)

# For grayscale images
model = SimpleCNN(num_classes=10, input_channels=1)
```

## Expected Results

After 5 epochs of training on CIFAR-10, you should expect:
- Training accuracy: ~60-70%
- Test accuracy: ~55-65%

For better results, you can:
- Increase the number of epochs
- Adjust the learning rate
- Add data augmentation
- Modify the architecture

## CIFAR-10 Classes

The model is trained to classify:
0. airplane
1. automobile
2. bird
3. cat
4. deer
5. dog
6. frog
7. horse
8. ship
9. truck

## System Requirements

- Python 3.8+
- PyTorch 2.0+
- GPU recommended but not required (training will be slower on CPU)

## Notes

- First run will download the CIFAR-10 dataset (~170MB)
- Training on CPU takes approximately 5-10 minutes per epoch
- Training on GPU (CUDA) takes approximately 1-2 minutes per epoch
