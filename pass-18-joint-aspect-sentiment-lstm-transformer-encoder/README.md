#JointAspectSentimentAnalyzer

A lightweight PyTorch model that jointly extracts aspects and classifies their sentiment using a shared hierarchical encoder, enabling end-to-end training without error-propagation bottlenecks.

---

## Features

- End-to-end aspect extraction and sentiment classification  
- Shared contextual embeddings via a joint LSTM-Transformer encoder  
- Single loss function back-propagates gradients to refine both aspect and sentiment predictions  
- Batch inference that processes multiple sentences concurrently for speed  
- Simple Python API for easy integration into other projects  

---

## Architecture

The pipeline begins with tokenization of raw text, followed by an embedding layer that maps tokens to dense vectors. These vectors flow into a shared hierarchical encoder that combines a Transformer block for global context with an LSTM layer for sequential modeling. The encoder's output feeds two heads: an aspect extraction head that predicts aspect spans and a sentiment classifier that assigns polarity to each aspect. Both heads are trained jointly under a single loss, allowing gradients from sentiment predictions to update the encoder and improve aspect representations. During inference, the model runs the encoder once and extracts both aspects and their sentiments in a single forward pass.

```
Input Text → Tokenize → Embedding → Shared Encoder → [Aspect Head] + [Sentiment Head] → Output Labels
```

---

## Installation

```bash
git clone https://github.com/awesomeai/joint-aspect-sentiment
cd joint-aspect-sentiment
pip install -r requirements.txt
```

---

## Usage

### Python API

```python
from main import run_demo

# Classify sentiment of a single sentence
result = run_demo("I love this product!")
print(result)  # Example output: {'sentiment': 'positive', 'aspect': 'product quality'}

# Classify multiple sentences at once
sentences = [
    "The battery life is terrible.",
    "The camera captures amazing photos."
]
results = run_demo(sentences)
print(results)
```

---

## File Overview

| File      | Description |
|-----------|-------------|
| `data.py` | Loads a small sample dataset of labeled sentences, tokenizes them, and builds a vocabulary for training. |
| `model.py` | Defines the `JointEncoder` class, which combines the shared Transformer-LSTM encoder with aspect and sentiment heads. |
| `train.py` | Handles the training loop, computes the joint loss, and updates model parameters. |
| `main.py` | Provides a command-line interface that loads data, optionally trains the model, and runs inference on example sentences. |
| `utils.py` | Supplies helper utilities for padding sequences, calculating metrics, and loading environment variables. |
| `requirements.txt` | Lists all Python dependencies required to run the project. |
| `README.md` | Documents the project setup, usage, architecture, and other details. |

---

## Models

| Model / Component | Purpose |
|-------------------|---------|
| `JointEncoder` | Provides shared contextual embeddings that are used both for aspect extraction and sentiment classification. |

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_DIM` | `128` | Dimensionality of the hidden layers in the encoder. |

Copy `.env.example` to `.env` and fill in your values.

---

## Limitations

- The current implementation uses a fixed-size vocabulary; very large corpora may require dynamic vocabulary expansion.  
- Joint training assumes that aspect and sentiment signals are sufficiently aligned; noisy data can affect convergence.

---

## License

MIT