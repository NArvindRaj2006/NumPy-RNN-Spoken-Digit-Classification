# NumPy RNN from Scratch for Spoken-Digit Classification

This project implements a vanilla Recurrent Neural Network (RNN) and backpropagation through time (BPTT) using NumPy, verifies gradients numerically, visualizes hidden-state evolution, and classifies spoken digits from MFCC sequences.

## Features
- Vanilla RNN forward propagation implemented with NumPy.
- Manual BPTT gradients for all trainable parameters.
- Central finite-difference numerical gradient checking.
- Hidden-state evolution visualizations.
- Spoken-digit recognition using MFCC feature sequences.
- Training curves, classification report, and confusion matrix.
- Saves MFCC data, NumPy model parameters, and metrics.

## Dataset
The notebook accepts prepared MFCC sequences in an `.npz` file containing:
- `X`: `(samples, time_steps, features)`
- `y`: digit labels 0–9
- Optional `lengths`: valid sequence lengths

If no prepared `.npz` file is supplied, the notebook downloads the Free Spoken Digit Dataset (FSDD) and extracts MFCCs using librosa.

## Run
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```
Open `NumPy_RNN_Spoken_Digits.ipynb` and run all cells.

## Repository structure
```text
NumPy-RNN-Spoken-Digits/
├── NumPy_RNN_Spoken_Digits.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── artifacts/   # generated after running notebook
```

## Important implementation note
The RNN forward pass, softmax, cross-entropy loss, BPTT gradients, gradient clipping, and Adam updates are implemented with NumPy. Librosa is used for MFCC feature extraction; scikit-learn is used for splitting and evaluation metrics.
