"""
Neural Network Training Script

"""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import torch.nn as nn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from torchmetrics import Accuracy
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import joblib
import json


# Random seed for reproducibility
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)

# Check device (mps in my case)
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

# Action definitions
ACTIONS = {
    0: "Move X left",
    1: "Move X right",
    2: "Move Y forward",
    3: "Move Y backward",
    4: "Move down",
    5: "Move up",
    6: "Gripper open",
    7: "Gripper close"
}

class StateActionDataset(Dataset):
    """
    Dataset class for loading training data.
    """
    def __init__(self, features, labels):
        """
        Initialize the dataset with features and labels.
        :param self: Dataset object
        :param features: Info about workspace
        :param labels: Action to take
        :return:
        """
        self.features = torch.FloatTensor(features) # Features are float
        self.labels = torch.LongTensor(labels) # Label is int

    def __len__(self):
        """
        Get the length of the dataset.
        :param self: Dataset object
        :return: Length of dataset
        """
        return len(self.labels)

    def __getitem__(self, idx):
        """
        Get an item from the dataset.
        :param self: Dataset object
        :param idx: Index of the item
        :return: Feature and label at the given index
        """
        return (
            self.features[idx],
            self.labels[idx]
        )


class NeuralNetwork(nn.Module):
    def __init__(self, hidden_sizes, dropout_rate):
        """
        Initialize the neural network.
        :param hidden_sizes: List of hidden layer sizes
        :param dropout_rate: Dropout rate
        :return: None
        """
        super().__init__()

        input_size = 8
        output_size = 8

        layers = []
        prev = input_size

        # Create hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev = hidden_size
        # Output layer
        layers.append(nn.Linear(prev, output_size))

        # Combine layers, list has to be unpacked
        self.neuralnetwork = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the network.
        :param x: State vector
        :return: Action scores
        """
        return self.neuralnetwork(x)


def preprocess_data():
    """
    Preprocess the dataset: load, split, scale, and compute class weights.
    :return: X_train, X_test, y_train, y_test, class_weight, scaler, non_binary_features
    """
    # Load dataset from CSV file and split into features and labels
    data = pd.read_csv('state_action_dataset.csv').values
    features = data[:, :-1]  # All columns except the last
    labels = data[:, -1]  # Last column

    print("="*50)
    print("PREPROCESSING DATA")

    # Split data into train and test
    test_size = 0.2
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")

    scaler = StandardScaler()
    # Only normalise the features that are not binary
    non_binary_features = [0, 1, 2, 3, 6, 7]

    # Scale only those specific columns in train set
    train_cols_to_scale = X_train[:, non_binary_features]

    # Create box plots before scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.boxplot(train_cols_to_scale, tick_labels=[f'A{i}' for i in non_binary_features])
    ax1.set_title('Before Scaling')
    ax1.set_ylabel('Value')
    ax1.set_xlabel('Feature')

    train_cols_scaled = scaler.fit_transform(train_cols_to_scale)
    X_train[:, non_binary_features] = train_cols_scaled

    # Scale only those specific columns in test set
    test_cols_to_scale = X_test[:, non_binary_features]
    test_cols_scaled = scaler.transform(test_cols_to_scale) # Use same scaler
    X_test[:, non_binary_features] = test_cols_scaled

    # Create box plots after scaling
    ax2.boxplot(train_cols_scaled, tick_labels=[f'A{i}' for i in non_binary_features])
    ax2.set_title('After Scaling')
    ax2.set_ylabel('Value')
    ax2.set_xlabel('Feature')

    plt.tight_layout()
    # plt.show()

    # Compute class weights
    class_count = np.bincount(labels.astype(int))
    total_samples = len(labels)
    num_classes = len(class_count)

    # Compute class weights to handle class imbalance
    class_weight = total_samples / (num_classes * class_count) # Inverse freq
    class_weight = torch.FloatTensor(class_weight) # Convert to tensor
    print("=" * 50)

    return X_train, X_test, y_train, y_test, class_weight, scaler, non_binary_features


def train_model(model, train_loader, test_loader, loss_fn, optimiser, epochs, patience):
    """
    Train the neural network model with early stopping.
    :param model: Neural network model
    :param train_loader: DataLoader for training data
    :param test_loader: DataLoader for testing data
    :param loss_fn: Loss function
    :param optimiser: Optimiser
    :param epochs: Number of epochs to train
    :param patience: Number of epochs to wait before stopping if no improvement
    :return: Dictionary containing training and testing loss and accuracy over epochs
    """
    # Accuracy metric
    num_classes = 8
    train_accuracy = Accuracy(task='multiclass', num_classes=num_classes).to(device)
    test_accuracy = Accuracy(task='multiclass', num_classes=num_classes).to(device)

    runs = {
        'train_loss': [],
        'train_accuracy': [],
        'test_loss': [],
        'test_accuracy': []
    }

    # Early stopping variables
    best_test_loss = float('inf')
    best_model_state = None
    epochs_without_improvement = 0

    print("\n" + "="*50)
    print("TRAINING MODEL")
    print(f"Using {device} device")

    for i in range(epochs):
        model.train()
        train_loss = []

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimiser.zero_grad() # Reset gradients
            outputs = model(features) # Make predictions
            loss = loss_fn(outputs, labels) # Compute loss
            loss.backward() # Backpropagation
            optimiser.step() # Update learning weights

            # Accumulate loss
            train_loss.append(loss.item())
            train_accuracy.update(outputs, labels)

        train_loss = sum(train_loss) / len(train_loss) # Average loss
        train_acc = train_accuracy.compute().item() # Compute accuracy
        train_accuracy.reset()  # Reset for next epoch

        # Evaluate on test set
        model.eval()
        test_loss = []

        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(device)
                labels = labels.to(device)

                outputs = model(features)
                loss = loss_fn(outputs, labels)

                test_loss.append(loss.item())
                test_accuracy.update(outputs, labels)

        test_loss = sum(test_loss) / len(test_loss)
        test_acc = test_accuracy.compute().item()  # Calculate accuracy
        test_accuracy.reset()  # Reset for next epoch

        runs['train_loss'].append(train_loss)
        runs['train_accuracy'].append(train_acc)
        runs['test_loss'].append(test_loss)
        runs['test_accuracy'].append(test_acc)

        # Early stopping check
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_model_state = model.state_dict().copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Print progress every 10 epochs
        if (i + 1) % 10 == 0:
            print(
                f"Epoch {i + 1:3d}/{epochs}: "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}"
            )

        # Stop if no improvement
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping triggered after {i + 1} epochs")
            print(f"Best test loss: {best_test_loss:.4f}")
            break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Restored best model weights")

    print("Training complete :)")
    print("=" * 50)

    return runs


def test_model(model, test_loader):
    """
    Test the neural network model.
    :param model: Neural network model
    :param test_loader: DataLoader for testing data
    :return: All true labels and predicted labels as numpy arrays
    """
    model.eval()
    all_predictions = []
    all_labels = []

    print("\n" + "="*50)
    print("TESTING MODEL")

    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)
            _, predicted = torch.max(outputs.data, 1) # Get predicted class (indices)

            # Make sure running on cpu for numpy
            all_predictions.extend(predicted.cpu().numpy()) # Convert to numpy and store
            all_labels.extend(labels.cpu().numpy()) # Convert to numpy and store

    print("Testing complete :)")
    print("=" * 50)
    return np.array(all_labels), np.array(all_predictions) # Return as numpy arrays


def save_model(model, scaler, hidden_sizes, dropout_rate, non_binary_features):
    """
    Save the trained model and scaler to disk.
    :param model: Trained neural network model
    :param scaler: Scaler used for data preprocessing
    :param hidden_sizes: List of hidden layer sizes
    :param dropout_rate: Dropout rate
    :param non_binary_features: List of indices of non-binary features
    :return: None
    """
    # Save model configuration
    json_model = {
        'hidden_sizes': hidden_sizes,
        'dropout_rate': dropout_rate,
        'non_binary_features': non_binary_features
    }
    with open('model_config.json', 'w') as f:
        json.dump(json_model, f)

    # Save model state
    torch.save(model.state_dict(), 'trained_model.pth')
    # Save scaler
    joblib.dump(scaler, 'scaler.save')
    print("Model and scaler saved.")


def training_history(runs):
    """
    Plot training and testing loss and accuracy over epochs.
    :param runs: Dictionary containing training and testing loss and accuracy over epochs
    :return: None
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(runs['train_loss']) + 1) # Num epochs

    # Plot loss
    ax1.plot(epochs, runs['train_loss'], label='Train Loss')
    ax1.plot(epochs, runs['test_loss'], label='Test Loss')
    ax1.set_title('Loss over Epochs')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()

    # Plot accuracy
    ax2.plot(epochs, runs['train_accuracy'], label='Train Accuracy')
    ax2.plot(epochs, runs['test_accuracy'], label='Test Accuracy')
    ax2.set_title('Accuracy over Epochs')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    plt.tight_layout()
    plt.show()
    # plt.savefig('train_accuracy.png')


def confusion_matrix_plot(y_true, y_pred):
    """
    Plot confusion matrix.
    :param y_true: True labels
    :param y_pred: Predicted labels
    :return: None
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))

    labels = list(ACTIONS.values()) # Get action names

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)

    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    plt.tight_layout()
    plt.show()


def main():
    print("\n" + "=" * 50)
    print("NEURAL NETWORK TRAINING")

    batch_size = 64
    learning_rate = 0.001
    epochs = 200

    hidden_sizes = [128, 64]
    dropout_rate = 0.2
    patience = 20

    # Load and preprocess data
    X_train, X_test, y_train, y_test, class_weight, scaler, non_binary_features = preprocess_data()

    # Datasets
    train_dataset = StateActionDataset(X_train, y_train)
    test_dataset = StateActionDataset(X_test, y_test)

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Init model
    model = NeuralNetwork(hidden_sizes, dropout_rate).to(device)

    # Loss function with class weights
    class_weight = class_weight.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)

    # Optimiser
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Train model
    runs = train_model(model, train_loader, test_loader, loss_fn, optimiser, epochs, patience)

    # Test model
    y_true, y_pred = test_model(model, test_loader)

    # Plot training and confusion matrix
    training_history(runs)
    confusion_matrix_plot(y_true, y_pred)

    # Classification report
    report = classification_report(y_true, y_pred, target_names=list(ACTIONS.values()))
    print(f"Classification Report\n{report}")

    # Save model and scaler
    save_model(model, scaler, hidden_sizes, dropout_rate, non_binary_features)


if __name__ == "__main__":
    main()
