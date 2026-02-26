# Import required libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load the model from checkpoint
def load_model(checkpoint_path):
    """Load the trained model from the given checkpoint path."""
    model = torch.load(checkpoint_path)
    return model

# Evaluate the model
def evaluate_model(model, test_loader, device):
    """Evaluate the model on the test data."""
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = nn.CrossEntropyLoss()(output, target)
            test_loss += loss.item()
            _, predicted = torch.max(output, 1)
            correct += (predicted == target).sum().item()

    accuracy = correct / len(test_loader.dataset)
    return test_loss / len(test_loader), accuracy

# Calculate evaluation metrics
def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    return accuracy, precision, recall, f1

# Visualize results
def visualize_results(y_true, y_pred):
    """Visualize the results using a confusion matrix."""
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, cmap="Blues")
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.show()

# Report performance
def report_performance(test_loss, accuracy, precision, recall, f1):
    """Report the performance of the model."""
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

# Main function
def main():
    # Load the model from checkpoint
    model = load_model("model_checkpoint.pth")

    # Load the test data
    test_data = np.load("test_data.npy")
    test_labels = np.load("test_labels.npy")

    # Create a data loader for the test data
    test_loader = DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(test_data), torch.from_numpy(test_labels)), batch_size=32, shuffle=False)

    # Evaluate the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loss, accuracy = evaluate_model(model, test_loader, device)

    # Calculate evaluation metrics
    y_true = test_labels
    y_pred = model(torch.from_numpy(test_data)).argmax(dim=1).numpy()
    accuracy, precision, recall, f1 = calculate_metrics(y_true, y_pred)

    # Visualize results
    visualize_results(y_true, y_pred)

    # Report performance
    report_performance(test_loss, accuracy, precision, recall, f1)

if __name__ == "__main__":
    main()