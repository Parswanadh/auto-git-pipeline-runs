from typing import List, Dict, Any, Tuple, Iterator, Optional
import random
import torch

# Special tokens used throughout the pipeline
PAD_TOKEN: str = "[PAD]"
UNK_TOKEN: str = "[UNK]"
CLS_TOKEN: str = "[CLS]"
SEP_TOKEN: str = "[SEP]"


def load_sample_data() -> Tuple[List[str], List[int]]:
    """
    Load a small set of example sentences together with their sentiment labels.
    Positive sentiment is encoded as 1, negative sentiment as 0.
    Returns:
        Tuple containing:
            - List of raw sentence strings.
            - List of integer sentiment labels (0 for Negative, 1 for Positive).
    """
    sentences = [
        "I love this product, it works great!",
        "The battery drains too fast, very disappointing.",
        "Excellent service, will buy again.",
        "Terrible experience, the device broke after a day.",
        "Amazing quality and fast shipping."
    ]
    labels = [1, 0, 1, 0, 1]  # 1 = Positive, 0 = Negative
    return sentences, labels


def tokenize_texts(texts: List[str], tokenizer: Any) -> List[List[str]]:
    """
    Convert a list of raw text strings into token lists using the provided tokenizer.
    The tokenizer is expected to have a ``tokenize`` method; if it does not,
    the function falls back to a simple whitespace split with lower-casing.
    Special tokens are added to each sequence:
        - CLS at the beginning
        - SEP at the end
    The implementation is deliberately simple to keep dependencies minimal.
    Args:
        texts: List of raw sentences.
        tokenizer: Tokenizer object; if it provides a ``tokenize`` callable,
            it will be used, otherwise a basic split is performed.
    Returns:
        List of token lists, each list representing a tokenized sentence.
    """
    tokenized_sentences: List[List[str]] = []
    for text in texts:
        if hasattr(tokenizer, "tokenize") and callable(getattr(tokenizer, "tokenize", None)):
            tokens = tokenizer.tokenize(text)
        else:
            tokens = text.lower().split()
        # Add special tokens
        tokens_with_special = [CLS_TOKEN] + tokens + [SEP_TOKEN]
        tokenized_sentences.append(tokens_with_special)
    return tokenized_sentences


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate a batch of dictionary samples into a single dictionary suitable for
    PyTorch DataLoader consumption. The function pads token sequences to the
    maximum length in the batch using ``PAD_TOKEN`` and creates an attention mask.
    It also stacks integer sentiment labels into a tensor.
    Args:
        batch: List of dictionaries, each produced by ``SentimentDataset.__getitem__``.
               Expected keys include ``tokens`` (list of tokens) and ``label`` (int).
    Returns:
        Dictionary with the following keys:
            - ``input_ids``: List of padded token lists (one per batch element).
            - ``attention_mask``: List of 0/1 masks indicating non-pad tokens.
            - ``labels``: ``torch.Tensor`` of shape ``[batch_size]`` containing labels.
    """
    if not batch:
        return {}

    # Determine maximum sequence length in the batch
    max_len = max(len(item["tokens"]) for item in batch)

    input_ids: List[List[str]] = []
    attention_mask: List[List[int]] = []
    labels: List[int] = []

    for item in batch:
        tokens = item["tokens"]
        # Pad token list to max_len
        padded_tokens = tokens + [PAD_TOKEN] * (max_len - len(tokens))
        input_ids.append(padded_tokens)

        # Build attention mask (1 for real tokens, 0 for padding)
        mask = [1 if tok != PAD_TOKEN else 0 for tok in padded_tokens]
        attention_mask.append(mask)

        labels.append(item["label"])

    # Convert labels to a torch tensor (dtype long for CrossEntropyLoss compatibility)
    label_tensor = torch.tensor(labels, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": label_tensor,
    }


class SentimentDataset:
    """
    PyTorch-compatible dataset that wraps raw text sentences and their sentiment
    labels, providing tokenized inputs ready for the model.
    """

    def __init__(self, texts: List[str], labels: List[int], tokenizer: Any) -> None:
        """
        Args:
            texts: List of raw sentence strings.
            labels: List of integer sentiment labels (0 = Negative, 1 = Positive).
            tokenizer: Tokenizer object used to convert raw text into token lists.
        """
        if len(texts) != len(labels):
            raise ValueError("Number of texts and labels must match.")
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Retrieve and tokenize a single sample.
        Returns a dictionary with keys:
            - ``tokens``: List of tokens (including CLS/SEP) for the sentence.
            - ``label``: Integer sentiment label.
        """
        text = self.texts[idx]
        label = self.labels[idx]
        tokenized = tokenize_texts([text], self.tokenizer)[0]
        return {"tokens": tokenized, "label": label}


class DataLoader:
    """
    Simple data loader that batches samples from a ``SentimentDataset`` using
    ``collate_fn``. It supports optional shuffling of sample order.
    """

    def __init__(self, dataset: SentimentDataset, batch_size: int, shuffle: bool = True) -> None:
        """
        Args:
            dataset: Instance of ``SentimentDataset`` providing the data.
            batch_size: Number of samples per batch.
            shuffle: If True, shuffle the sample indices before each epoch.
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self._indices = list(range(len(dataset)))
        if shuffle:
            random.shuffle(self._indices)
        self._current_idx = 0

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """Return the iterator object itself."""
        return self

    def __next__(self) -> Dict[str, Any]:
        """Generate the next batch; raise StopIteration when exhausted."""
        if self._current_idx >= len(self._indices):
            raise StopIteration

        # Determine the slice of indices for this batch
        batch_indices = self._indices[
            self._current_idx : self._current_idx + self.batch_size
        ]
        batch: List[Dict[str, Any]] = [self.dataset[i] for i in batch_indices]
        collated = collate_fn(batch)
        self._current_idx += self.batch_size
        return collated

    def __len__(self) -> int:
        """Return the number of batches (rounded up)."""
        return (len(self._indices) + self.batch_size - 1) // self.batch_size