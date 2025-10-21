"""
Test script for SimpleCNN model.
This script demonstrates training and testing the CNN on CIFAR-10 dataset.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from simple_cnn import SimpleCNN
import time


def train_model(model, train_loader, criterion, optimizer, device, num_epochs=5):
    """
    Train the CNN model.

    Args:
        model: The neural network model
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimization algorithm
        device: Device to train on (cuda or cpu)
        num_epochs: Number of training epochs

    Returns:
        model: Trained model
    """
    model.train()
    print(f"\n{'='*60}")
    print(f"Starting Training on {device}")
    print(f"{'='*60}\n")

    for epoch in range(num_epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        start_time = time.time()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Print progress every 100 batches
            if (batch_idx + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], '
                      f'Batch [{batch_idx+1}/{len(train_loader)}], '
                      f'Loss: {loss.item():.4f}')

        epoch_time = time.time() - start_time
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total

        print(f'\nEpoch [{epoch+1}/{num_epochs}] Summary:')
        print(f'  Time: {epoch_time:.2f}s')
        print(f'  Average Loss: {epoch_loss:.4f}')
        print(f'  Training Accuracy: {epoch_acc:.2f}%\n')

    print(f"{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}\n")

    return model


def test_model(model, test_loader, device):
    """
    Test the CNN model.

    Args:
        model: The trained neural network model
        test_loader: DataLoader for test data
        device: Device to test on (cuda or cpu)

    Returns:
        float: Test accuracy
    """
    model.eval()
    correct = 0
    total = 0

    print(f"\n{'='*60}")
    print(f"Starting Testing on {device}")
    print(f"{'='*60}\n")

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}% ({correct}/{total})')
    print(f"{'='*60}\n")

    return accuracy


def main():
    """Main function to run the CNN training and testing."""

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    num_epochs = 5
    num_classes = 10

    # Data transformations
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Load CIFAR-10 dataset
    print("\nDownloading/Loading CIFAR-10 dataset...")
    train_dataset = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Initialize model
    model = SimpleCNN(num_classes=num_classes, input_channels=3).to(device)
    model.get_model_summary()

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Train the model
    model = train_model(model, train_loader, criterion, optimizer, device, num_epochs)

    # Test the model
    accuracy = test_model(model, test_loader, device)

    # Save the model
    model_path = 'simple_cnn_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    # Optional: Load and test the saved model
    print("\nTesting loaded model...")
    loaded_model = SimpleCNN(num_classes=num_classes, input_channels=3).to(device)
    loaded_model.load_state_dict(torch.load(model_path))
    loaded_accuracy = test_model(loaded_model, test_loader, device)

    print(f"\n{'='*60}")
    print("All tests completed successfully!")
    print(f"Final Test Accuracy: {accuracy:.2f}%")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
