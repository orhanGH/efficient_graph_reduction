# efficient_graph_reduction

Bachelor project for evaluating efficient graph reduction and coarsening methods on graph datasets.

## Features

- Graph data loading and preprocessing utilities
- Multiple graph reduction/coarsening methods
- Graph neural-network experiment runners
- Generated logs and experiment result directories

## Setup

```bash
python -m pip install -r requirements.txt
```

Some dependencies, especially `pyg-lib`, `torch-sparse`, and `torch-scatter`, may require versions compatible with your PyTorch and CUDA installations.

## Usage

Run the main experiment entry point from the repository root:

```bash
python main.py
```

Method-specific behavior is implemented under `methods/`; reusable utilities are under `utils/`.

## Repository layout

- `main.py` - experiment entry point
- `methods/` - graph reduction and model implementations
- `utils/` - shared graph and training utilities
- `data/` - local datasets or dataset placeholders
- `logs/` - runtime logs
- `results/` - generated experiment outputs

## About me

Hi, I'm **Orhan Ugur** ([@orhanGH](https://github.com/orhanGH)). This repository is part of my work in machine learning, physics, data processing, and software development.
