# Context Management with Beacon Memory

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![Style](https://img.shields.io/badge/code%20style-black-000000.svg)

A demonstration of **Beacon Memory** (a learned memory token strategy) implemented on a custom **Tiny Transformer** with **RoPE** (Rotary Positional Embeddings). This project explores how to compress infinite context into a fixed-size memory buffer using special `<BEACON>` tokens.

## Key Features

*   **Custom Tokenizer**: BPE (Byte-Pair Encoding) trained from scratch on SEC 10-K filings.
*   **Tiny Transformer**: A lightweight Llama-style model with:
    *   **RoPE**: Rotary Positional Embeddings for relative position awareness.
    *   **RMSNorm** & **SwiGLU**: Modern architectural components.
*   **Beacon Memory**: A novel context management policy:
    *   Inserts `<BEACON>` tokens at fixed intervals.
    *   Compresses the KV Cache by discarding "garbage" tokens but retaining `<BEACON>` tokens (compressed summaries) and recent history (sliding window).
*   **Interactive Demo**: Streamlit app to test "Needle in a Haystack" retrieval interactively.

## Results & Performance

**Memory Efficiency vs. Context Length**
![Memory Comparison](figures/memory_vs_length.png)

The graph above demonstrates how Beacon Memory scales efficiently (Green) compared to storing the Full Context (Blue), while maintaining the ability to retrieve information that Sliding Window (Orange) fails to access.

## Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/context-mgmt-demo.git
cd context-mgmt-demo

# Install dependencies
pip install -r requirements.txt
```

## System Architecture

### Tokenizer (`tokenizer/`)
- **Algorithm**: Byte-Pair Encoding (BPE)
- **Vocabulary**: 4096 tokens (trained on financial corpus)
- **Special Tokens**: `<UNK>`, `<PAD>`, `<BOS>`, `<EOS>`, `<BEACON>`

### Model (`model/`)
- **Framework**: PyTorch
- **Architecture**: Decoder-only Transformer
- **Embeddings**: Rotary Positional Embeddings (RoPE)
- **Activation**: SwiGLU (Swish Gated Linear Unit)
- **Normalization**: RMSNorm (Root Mean Square Normalization)

### Memory Policy (`beacons/`)
- **Beacon Insertion**: Stride-based insertion (every 32 tokens).
- **Compression Strategy**: 
    - `Full`: Retain all KV pairs.
    - `Sliding`: Retain only last $K$ KV pairs.
    - `Beacon`: Retain all `<BEACON>` KV pairs + last $K$ KV pairs.

## References
*   [**RoFormer**: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) - Su et al.
*   [**SwiGLU**: GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) - Shazeer.
*   [**RMSNorm**: Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) - Zhang/Sennrich.
*   [**MemGPT**: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) - Packer et al. (Inspiration for memory management).

## Usage

### 1. Train the Model
Train the model on the "Needle in a Haystack" synthetic task to learn retrieval.
```bash
python train.py
```
This saves checkpoints to `checkpoints/`.

### 2. Run Evaluation Sweep
Generate accuracy/memory plots across different context lengths.
```bash
python -m eval.runner
```
Results are saved to `results/sweep_results.csv` and plotted in `figures/`.

### 3. Interactive Demo
Launch the web interface to play with the model.
```bash
streamlit run app.py
```

## Results & Visualization
The `eval/runner.py` script compares the three memory modes.
- **Accuracy**: Beacon Memory maintains high retrieval accuracy even as context length increases, whereas Sliding Window fails completely once the needle falls out of the window.
- **Memory**: Beacon Memory usage grows much slower than Full Context (O(N/stride + K) vs O(N)).

## Directory Structure
```
context_mgmt_demo/
├── app.py              # Streamlit Frontend
├── configs.yaml        # Hyperparameters
├── train.py            # Training Loop
├── beacons/            # Memory Logic
├── data/               # Data Loaders (SEC & Synthetic)
├── eval/               # Evaluation & Inference
├── model/              # Transformer Architecture
├── tokenizer/          # BPE Tokenizer
└── viz/                # Plotting Scripts
```

