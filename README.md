# Graph-Based Financial Fraud Detection

This project builds a transaction fraud detector with PyTorch Geometric and GraphSAGE. It converts a tabular transaction dataset into a homogeneous graph where each transaction is a node and shared identifiers, such as card and device IDs, create edges between related transactions.

The model is trained as a node classification task with class-weighted cross-entropy to handle the fraud imbalance. Evaluation reports Accuracy, ROC-AUC, Average Precision, Precision, Recall, and F1.


- Uses graph machine learning for a realistic fraud detection use case.
- Converts tabular transactions into a graph from shared card/device relationships.
- Implements a GraphSAGE node classifier with PyTorch Geometric.
- Handles imbalanced fraud labels with class-weighted loss.
- Saves model weights, metrics, graph summaries, and transaction-level predictions.
- Includes synthetic data generation so recruiters and reviewers can run the project without private data.
- Includes unit tests for graph construction, metrics, and data generation.

## Project Structure

```text
.
├── configs/default.yaml
├── scripts/
│   ├── generate_synthetic_data.py
│   └── train_demo.py
├── src/graph_fraud_detection/
│   ├── cli.py
│   ├── dataset.py
│   ├── graph.py
│   ├── metrics.py
│   ├── model.py
│   ├── synthetic.py
│   └── train.py
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```



## How the Graph Is Built

Each transaction is a node. Two transactions receive an undirected edge when they share one of the configured identifiers, such as `card_id` or `device_id`.

To keep the graph scalable, each identifier group is sorted by timestamp and connected only to a bounded number of nearby transactions. This captures repeated activity patterns without creating huge cliques for frequently used identifiers.

## Model

The model uses GraphSAGE convolution layers:

```text
transaction features + edge_index -> GraphSAGE -> fraud / non-fraud logits
```

Fraud is usually rare, so the training loop computes class weights from the training split and uses weighted cross-entropy.

## Evaluation

The training pipeline reports:

- Accuracy
- ROC-AUC
- Average Precision
- Precision
- Recall
- F1

ROC-AUC and Average Precision are especially useful for fraud detection because they evaluate ranking quality under class imbalance.

## Tests

The unit tests avoid Torch imports so they can run in lightweight environments:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

On PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests
```


Built a graph-based financial fraud detection pipeline using PyTorch Geometric and GraphSAGE, transforming tabular transactions into a homogeneous transaction graph through shared card/device identifiers, training an imbalanced node classifier with class-weighted loss, and evaluating fraud detection quality with Accuracy, ROC-AUC, Average Precision, Precision, Recall, and F1.

