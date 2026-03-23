# Word2Vec

Skip-Gram with Negative Sampling (SGNS) implemented entirely in NumPy.

## Project Structure

```
├── word2vec.py       core model: embeddings, forward/backward pass, SGD updates
├── train.py          training pipeline: data loading, preprocessing, training loop
├── evaluate.py       similarity queries, analogy tasks, optional 2D visualization
├── utils/
│   ├── __init__.py   module exports
│   └── logging.py    experiment logging to file and console
├── config.yaml       hyperparameter configuration
├── pyproject.toml    project metadata and dependencies
├── data/             datasets folder
├── output/           trained models and training logs
└── README.md
```

## Setup

```bash
uv sync
source .venv/bin/activate
```

## Training

Hyperparameters are configured in `config.yaml`. Training logs are automatically saved to `output/training_log_YYYYMMDD_HHMMSS.txt`.

```bash
uv run train.py                     
```

## Evaluation

```bash
uv run evaluate.py                       # similarity + analogy tables
uv run evaluate.py --plot                # 2D PCA projection
uv run evaluate.py --plot --method tsne  # t-SNE projection (requires scikit-learn)
```

## Architecture

Two embedding matrices are learned jointly:

| Matrix   | Shape  | Role                            |
|----------|--------|---------------------------------|
| `W_in`   | (V, D) | Center-word (input) embeddings  |
| `W_out`  | (V, D) | Context-word (output) embeddings|

## Hyperparameters

Configure via `config.yaml`:

| Parameter          | Default | Description                         |
|--------------------|---------|-------------------------------------|
| `dataset`          | text8   | Dataset identifier (text8, tiny, custom) |
| `dim`              | 100     | Embedding dimensionality            |
| `window`           | 5       | Context window size                 |
| `neg`              | 5       | Number of negative samples per pair |
| `epochs`           | 5       | Number of training epochs           |
| `lr`               | 0.025   | Initial learning rate               |
| `min_count`        | 5       | Minimum word frequency cutoff       |
| `subsample`        | 0.001   | Subsampling threshold for frequent words |
| `seed`             | 42      | Random seed for reproducibility     |

