import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
import numpy as np

# Define the dataset class
class MLSecGuardDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = self.data[idx]
        label = self.labels[idx]
        return data, label

# Define the model
class MLSecGuardModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MLSecGuardModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train(args, model, device, train_loader, optimizer, scheduler, writer, epoch):
    model.train()
    total_loss = 0
    with tqdm(train_loader, desc=f"Epoch {epoch}") as pbar:
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = nn.CrossEntropyLoss()(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            writer.add_scalar("Train/Loss", loss.item(), epoch * len(train_loader) + batch_idx)
    scheduler.step()
    return total_loss / len(train_loader)

def main():
    parser = argparse.ArgumentParser(description="MLSecGuard Training Script")
    parser.add_argument("--data_path", type=str, required=True, help="Path to training data")
    parser.add_argument("--model_path", type=str, required=True, help="Path to save the model")
    parser.add_argument("--log_path", type=str, required=True, help="Path to log directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    args = parser.parse_args()

    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load data
    data = np.load(args.data_path)
    labels = np.load(args.data_path + "_labels.npy")
    dataset = MLSecGuardDataset(data, labels)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Initialize model, optimizer, and scheduler
    model = MLSecGuardModel(input_dim=data.shape[1], output_dim=len(np.unique(labels)))
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # Initialize tensorboard writer
    writer = SummaryWriter(args.log_path)

    # Train the model
    for epoch in range(1, args.epochs + 1):
        loss = train(args, model, device, train_loader, optimizer, scheduler, writer, epoch)
        writer.add_scalar("Train/EPOCH_Loss", loss, epoch)
        torch.save(model.state_dict(), os.path.join(args.model_path, f"epoch_{epoch}.pth"))

if __name__ == "__main__":
    main()