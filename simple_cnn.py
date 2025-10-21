"""
Simple CNN (Convolutional Neural Network) Implementation
This module provides a basic CNN architecture for image classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    A simple Convolutional Neural Network for image classification.

    Architecture:
    - Conv Layer 1: 32 filters, 3x3 kernel
    - Conv Layer 2: 64 filters, 3x3 kernel
    - Conv Layer 3: 128 filters, 3x3 kernel
    - Fully Connected Layer 1: 512 neurons
    - Fully Connected Layer 2: 10 output classes

    Args:
        num_classes (int): Number of output classes (default: 10)
        input_channels (int): Number of input channels (default: 3 for RGB)
    """

    def __init__(self, num_classes=10, input_channels=3):
        super(SimpleCNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)

        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 4, 512)  # Assumes 32x32 input image
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        """
        Forward pass of the CNN.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width)

        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        # Conv block 1: Conv -> BatchNorm -> ReLU -> Pool
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)  # 32x32 -> 16x16

        # Conv block 2: Conv -> BatchNorm -> ReLU -> Pool
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)  # 16x16 -> 8x8

        # Conv block 3: Conv -> BatchNorm -> ReLU -> Pool
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)  # 8x8 -> 4x4

        # Flatten the tensor
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

    def get_model_summary(self):
        """Print a summary of the model architecture."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        print(f"{'='*60}")
        print(f"Model: SimpleCNN")
        print(f"{'='*60}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"{'='*60}")


if __name__ == "__main__":
    # Example usage
    print("Creating SimpleCNN model...")
    model = SimpleCNN(num_classes=10, input_channels=3)

    # Print model summary
    model.get_model_summary()

    # Test with dummy input
    print("\nTesting with dummy input (batch_size=4, channels=3, 32x32)...")
    dummy_input = torch.randn(4, 3, 32, 32)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"Expected shape: (4, 10)")

    print("\n✓ Model created and tested successfully!")
