# GNN-base: Multimodal Graph Baseline

A clean, modular baseline for multimodal graph learning tasks built with **PyG** (PyTorch Geometric) and **Hydra** config management.

## Supported Tasks

| Task | Datasets | Metrics |
|:-----|:---------|:--------|
| **Node Classification** | books-nc, ele-fashion, Grocery, Movies, Reddit-S, Toys | Accuracy, Macro-F1 |
| **Link Prediction** | books-lp, cloth-copurchase, sports-copurchase | MRR, Hits@1/3/10 |

## Models

- **MLP** — No graph structure baseline (lower bound)
- **GCN** — Graph Convolutional Network (Kipf & Welling, ICLR 2017)
- **GAT** — Graph Attention Network (Veličković et al., ICLR 2018)
- **GraphSAGE** — Sample and Aggregate (Hamilton et al., NeurIPS 2017)

## Quick Start

```bash
# 激活环境
conda activate openmag

# Node Classification with GCN on books-nc (default)
python src/main.py

# Switch model
python src/main.py model=gat

# Switch dataset and task
python src/main.py dataset=books_lp task=lp model=graphsage

# OpenMAG/MAGB-style node classification dataset
python src/main.py dataset=grocery task=nc model=gcn

# Override explicit visual/text feature files
python src/main.py dataset=grocery task=nc model=gcn \
  dataset.v_feature_path=/data1/guoquanjiang/yuanhf/data/Grocery/ImageFeature/Grocery_swinv2_large.npy \
  dataset.t_feature_path=/data1/guoquanjiang/yuanhf/data/Grocery/TextFeature/Grocery_Qwen2_VL_7B_Instruct_256_mean.npy

# Override parameters
python src/main.py model=gcn model.hidden_dim=128 task.n_epochs=50 task.n_runs=1
```

## Project Structure

```
GNN-base/
├── configs/                  # Hydra config
│   ├── config.yaml           # Main entry
│   ├── dataset/              # Per-dataset configs
│   ├── model/                # Per-model hyperparameters
│   └── task/                 # Per-task settings
├── src/
│   ├── main.py               # Entry point
│   ├── data/                 # Data loaders (mm-graph → PyG)
│   ├── models/               # GNN backbones (one file per model)
│   ├── tasks/                # NC/LP training runners
│   └── utils/                # Metrics, logging, seeds
└── requirements.txt
```

## Data Format

Two data formats are supported:

- `format: mm_graph`: MM-Graph Benchmark `.pt` features. Supported `feat_name` values include `clip`, `imagebind`, `t5vit`, and `t5dino`.
- `format: magb`: OpenMAG/MAGB DGL graphs with explicit `.npy` visual/text feature paths in `configs/dataset/*.yaml`.

## Design Decisions

- **PyG over DGL**: Consistent with OpenMAG benchmark; cleaner API for mini-batch training
- **Explicit modalities**: Loads visual/text features as `v_x` and `t_x`, then trains on `x = [v_x; t_x]`
- **Mini-batch evaluation for NC**: Uses NeighborLoader to avoid OOM on large graphs
- **Full-graph embedding for LP eval**: Runs one exact full-graph forward on the training adjacency, then ranks using fixed negative samples from edge_split
- **LP supervision-edge exclusion**: During GNN LP training, positive supervision edges and their reverse edges are removed from each sampled message-passing subgraph
- **Hydra configs**: Each model has its own yaml with hyperparameters; switch via command line
