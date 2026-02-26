# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
import torch
from transformers import AutoTokenizer

# Define a Dataset class for our data
class MLSecGuardDataset(Dataset):
    def __init__(self, data, tokenizer, max_len):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data.iloc[idx, 0]
        label = self.data.iloc[idx, 1]

        encoding = self.tokenizer.encode_plus(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# Load the dataset
def load_dataset(path):
    data = pd.read_csv(path)
    return data

# Preprocess the data
def preprocess_data(data):
    # Convert text to lowercase
    data['text'] = data['text'].apply(lambda x: x.lower())

    # Split the data into training and validation sets
    train_text, val_text, train_labels, val_labels = train_test_split(data['text'], data['label'], random_state=42, test_size=0.2, stratify=data['label'])

    # Create dataframes for training and validation sets
    train_data = pd.DataFrame({'text': train_text, 'label': train_labels})
    val_data = pd.DataFrame({'text': val_text, 'label': val_labels})

    return train_data, val_data

# Set up the data loader
def setup_data_loader(train_data, val_data, batch_size, max_len):
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

    # Create dataset instances
    train_dataset = MLSecGuardDataset(train_data, tokenizer, max_len)
    val_dataset = MLSecGuardDataset(val_data, tokenizer, max_len)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    return train_loader, val_loader

# Example usage
if __name__ == '__main__':
    # Load the dataset
    data = load_dataset('data.csv')

    # Preprocess the data
    train_data, val_data = preprocess_data(data)

    # Set up the data loader
    batch_size = 32
    max_len = 512
    train_loader, val_loader = setup_data_loader(train_data, val_data, batch_size, max_len)

    # Print the length of the data loaders
    print(f'Training data loader length: {len(train_loader)}')
    print(f'Validation data loader length: {len(val_loader)}')