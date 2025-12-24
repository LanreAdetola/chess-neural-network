# Chess Neural Network Training & UCI Engine (Azure ML + Local)

## Project Overview

This project trains a **chess policy neural network** from large `.pgn` files using **Azure Machine Learning**.  
The trained model learns to predict strong next moves based on historical games and is designed to be **exported and later deployed as a Lichess bot** via a UCI-compatible engine.

The focus of this project is:
- Supervised learning from human chess games
- Memory-safe training on large datasets
- Producing reusable, fine-tuneable model artifacts

---

## Why This Project Exists

A naive approach to training chess models loads **all games and positions into memory**, which fails on real datasets (hundreds of MB of PGNs).

This project solves that by using **streaming, batch-based training**, allowing millions of positions to be processed on CPU without crashing.

---

## Repository Structure

```
.
├── data/
│   └── *.pgn                 # Chess PGN files
├── models/
│   ├── policy_model.keras    # Trained neural network
│   └── move_to_int.json      # Move vocabulary (REQUIRED)
├── train_streaming.py        # Main training script
└── README.md
```

---

## Data Pipeline

### 1. PGN Loading
- PGN files are read sequentially from disk
- Progress bars show parsing status
- Number of PGN files is configurable

### 2. Board Encoding
Each board position is encoded as a tensor of shape:

```
8 × 8 × 12
```

- Channels 0–5: White pieces (pawn → king)
- Channels 6–11: Black pieces (pawn → king)
- One-hot encoding per square

This representation is standard for CNN-based chess models.

---

## Move Vocabulary (Critical)

Before training, the system performs a **first pass** over the PGNs to build a move dictionary:

```json
{
  "e2e4": 0,
  "g1f3": 1,
  ...
}
```

This mapping:
- Converts move strings to integers
- Is saved as `move_to_int.json`
- **Must never change** after training

Changing this file breaks inference and deployment.

---

## Neural Network Architecture

The model is a **policy network**:

- Convolutional layers extract spatial board patterns
- Dense layers learn higher-level decision logic
- Final softmax outputs probabilities for each possible move

This model:
- Learns chess intuition
- Does not search
- Does not calculate tactics

It is intentionally simple and fast.

---

## Training Strategy (Memory-Safe)

### Old (failed) approach
```
Load all games → extract all positions → train
```

### New (correct) approach
```
Stream PGNs → small batches → train incrementally → discard
```

Key points:
- Uses `train_on_batch`
- Processes a few thousand positions at a time
- Keeps RAM usage stable (< 3 GB)
- Suitable for Azure ML CPU compute

---

## Output Artifacts

After training:

```
models/
├── policy_model.keras
├── move_to_int.json
```

These files are:
- Portable
- Fine-tuneable
- Ready for UCI engine integration
- Suitable for Lichess deployment

---

## Fine-Tuning Support

The model can be fine-tuned later by:
- Loading `policy_model.keras`
- Reusing the same `move_to_int.json`
- Training on new PGN data with a lower learning rate

This enables iterative improvement and style specialization.

---

## Comparison with Other Engines

| Engine | Approach |
|------|--------|
| This project | Supervised policy network |
| Stockfish | Hand-crafted evaluation + deep search |
| AlphaZero | Neural networks + MCTS + self-play |

This project builds **intuition**, not calculation.

---

## Azure ML Notes

- TensorFlow is installed manually in the environment
- Training runs safely on CPU
- Models are saved as run artifacts
- Files can be downloaded after training

---

## Next Steps

Planned future work:
1. UCI engine wrapper
2. Shallow search integration
3. Lichess bot deployment
4. Fine-tuning from self-play

---

## Status

✅ Streaming training implemented  
✅ Memory-safe on large PGNs  
✅ Model export working  
⏳ UCI engine wrapper  
⏳ Lichess deployment  

---

## Summary

This project implements a robust, scalable pipeline for training a chess neural network from PGN files using Azure ML, producing reusable model artifacts suitable for fine-tuning and deployment as a Lichess bot.


---

## How to Run the Project (Local vs Azure ML)

This project can be run **locally** or on **Azure Machine Learning**.  
The training code is identical in both cases; only the environment setup differs.

---

### Option 1: Run Locally (Development / Testing)

This is recommended for:
- Debugging
- Small PGN subsets
- Understanding the pipeline

#### Requirements
- Python 3.10+
- 8–16 GB RAM (more is better)
- CPU is sufficient

#### Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install tensorflow==2.15.0 python-chess tqdm numpy
```

#### Folder structure

```
project/
├── data/
│   └── *.pgn
├── train_streaming.py
└── models/
```

#### Run training

```bash
python Test.ipynb
```

Artifacts will be saved to:

```
models/
├── policy_model.keras
├── move_to_int.json
```

---

### Option 2: Run on Azure Machine Learning (Large-Scale Training)

This is recommended for:
- Large PGN datasets (100MB+)
- Long training runs
- Reproducible experiments

#### Compute recommendations
- CPU instance with **high RAM** (DS/E-series)
- GPU is optional but not required
- Disk storage must fit PGN files

#### Environment setup (Notebook)

Install TensorFlow once per kernel:

```python
%pip install tensorflow==2.15.0 python-chess tqdm
```

Restart the kernel after installation.

#### Running the script

- Upload `Test.py` and `data/` to the workspace
- Run the script from a notebook or as an Azure ML job
- Monitor progress via logs and progress bars

#### Retrieving artifacts

After training:
- Go to **Jobs → Outputs + logs**
- Download:
  - `policy_model.keras`
  - `move_to_int.json`

These files are portable and can be used locally or deployed elsewhere.

---

### Important Notes

- Do **not** load all PGNs into memory
- Do **not** modify board encoding or move mapping between runs
- Always keep `policy_model.keras` and `move_to_int.json` together
- Azure ML is used for training only — Lichess deployment happens elsewhere

---

### Run the engine
- python uci_engine.py


Manual testing via UCI:

position startpos
go

position startpos moves d2d4
go

### The next upgrades are:

- Add 1-ply search (lookahead)

- Plug the engine into a GUI (Lichess-bot)