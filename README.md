# QLoRA Fine-Tuning on MacBook (Apple Silicon M-Series)

This project provides a clean, highly optimized setup for fine-tuning Hugging Face Large Language Models locally on Apple Silicon (M1/M2/M3/M4/M5 MacBooks) using Apple's native **MLX Framework** and **QLoRA** (Quantized Low-Rank Adaptation).

Using MLX allows us to leverage the **Unified Memory Architecture** of Apple Silicon chips. This means the CPU and GPU share the same memory pool, making it possible to load and fine-tune models like Llama 3 (3B or 8B) at 4-bit precision with Metal GPU acceleration.

---

## Technical Stack

*   **Core Framework:** [Apple MLX](https://github.com/ml-explore/mlx)
*   **Model Library:** [MLX-LM](https://github.com/ml-explore/mlx-examples/tree/main/llms)
*   **Default Base Model:** `mlx-community/Llama-3.2-3B-Instruct-4bit` (4-bit quantized Llama 3.2 3B)
*   **Target Device:** Apple Silicon GPU (Metal)

---

## Directory Structure

```text
llm_tuning/
├── .venv/                  # Python virtual environment (gitignored)
├── requirements.txt        # Python package dependencies
├── README.md               # Setup and usage documentation
├── data/
│   ├── prepare_data.py     # Script to generate/format training data
│   ├── train.jsonl         # Formatted training samples
│   └── valid.jsonl         # Formatted validation samples
└── src/
    ├── config.yaml         # Training hyperparameters
    ├── train.py            # Training execution runner
    ├── inference.py        # Text generation & testing script
    └── fuse.py             # Model fusion & export utility
```

---

## Step-by-Step Guide

### 1. Environment Setup

Open your terminal in the project directory and run the following:

```bash
# Create a virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate

# Install the dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation

MLX-LM fine-tuning expects data in the **JSON Lines (`.jsonl`)** format. Each line must be a JSON object with a single `"text"` key containing the prompt and response formatted together.

To set up a sample dataset for a test run, run the preparation script:

```bash
python data/prepare_data.py --format alpaca
```

This creates `data/train.jsonl` and `data/valid.jsonl` using the **Alpaca** instruction template:
```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{prompt}

### Response:
{completion}
```

> **Tip:** If you have custom datasets, you can edit `data/prepare_data.py` or create your own script to output `.jsonl` files formatted in the same structure.

### 3. Run QLoRA Fine-Tuning

Configure your training settings inside [src/config.yaml](file:///Users/govindsingh/Desktop/Projects/llm_tuning/src/config.yaml) (e.g., iterations, batch size, base model, learning rate). 

To start the training process, execute:

```bash
python src/train.py
```

*   By default, the script loads `mlx-community/Llama-3.2-3B-Instruct-4bit` (which downloads from Hugging Face on the first run and caches it locally).
*   It converts standard layers to LoRA adapters and updates them.
*   Checkpoints and final weights are saved to the `adapters/` folder.
*   To adjust the fine-tuning duration, open `src/config.yaml` and modify `iters` (e.g., set to `600` or `1000` for real tuning).

### 4. Test the Model (Inference)

To run inference and test how your fine-tuned model behaves, use `src/inference.py`.

#### Single Prompt
```bash
python src/inference.py --prompt "What is QLoRA?"
```

#### Interactive Chat Mode
If you do not specify a prompt, the script will enter an interactive loop:
```bash
python src/inference.py
```
*Type `exit` or `quit` to leave the chat.*

---

### 5. Fuse & Save the Model

Once you are satisfied with the fine-tuned results, you can merge the LoRA adapters directly into the base model to create a single standalone model:

```bash
python src/fuse.py --save_path fused_model
```

This merges the base model weights with the adapter weights and saves the output in the `fused_model/` directory. You can then run inference directly on this directory without loading adapters:

```bash
python src/inference.py --model fused_model --format plain --prompt "What is Apple MLX?"
```

---

## Memory and Performance Tuning

If you experience Out Of Memory (OOM) errors or slow performance:
1.  **Reduce Batch Size:** In `src/config.yaml`, lower the `batch_size` (e.g., from `4` to `2` or `1`).
2.  **Reduce Context Length:** Lower `max_seq_length` (e.g., from `2048` to `512` or `1024`).
3.  **Choose a Smaller Base Model:** Try a smaller model like `mlx-community/Qwen2.5-1.5B-Instruct-4bit`.
4.  **Use Gradient Checkpointing:** Ensure `grad_checkpoint: true` is set (this is enabled by default in `src/config.yaml` to save memory).
