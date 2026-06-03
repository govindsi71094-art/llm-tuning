import json
import os
import argparse

def generate_synthetic_data():
    """Generates a small synthetic dataset for testing the QLoRA pipeline."""
    qa_pairs = [
        {
            "prompt": "What is QLoRA?",
            "completion": "QLoRA (Quantized Low-Rank Adaptation) is an efficient fine-tuning technique that reduces memory usage by quantizing a model to 4-bit precision, then adding small learnable adapter weights (LoRA) that are updated during training."
        },
        {
            "prompt": "Explain Apple MLX framework.",
            "completion": "Apple MLX is an array framework designed specifically for machine learning research on Apple Silicon. It is optimized for the unified memory architecture of M-series chips, allowing fast local execution and training."
        },
        {
            "prompt": "How do you run MLX fine-tuning?",
            "completion": "You can run fine-tuning in MLX using the mlx_lm.lora command line tool, specifying the model, data directory, and training parameters such as iterations and batch size."
        },
        {
            "prompt": "What is the capital of France?",
            "completion": "The capital of France is Paris."
        },
        {
            "prompt": "Who wrote Hamlet?",
            "completion": "Hamlet was written by William Shakespeare."
        },
        {
            "prompt": "What is the speed of light?",
            "completion": "The speed of light is approximately 299,792 kilometers per second (186,282 miles per second) in a vacuum."
        },
        {
            "prompt": "Write a python function to add two numbers.",
            "completion": "Here is the python code:\n\ndef add_numbers(a, b):\n    return a + b"
        },
        {
            "prompt": "What does CPU stand for?",
            "completion": "CPU stands for Central Processing Unit."
        },
        {
            "prompt": "What is the largest ocean on Earth?",
            "completion": "The largest ocean on Earth is the Pacific Ocean."
        },
        {
            "prompt": "How does gradient descent work?",
            "completion": "Gradient descent is an optimization algorithm used to minimize a loss function by iteratively moving weights in the direction of steepest descent, defined by the negative gradient."
        },
        {
            "prompt": "What is the capital of Japan?",
            "completion": "The capital of Japan is Tokyo."
        },
        {
            "prompt": "Who painted the Mona Lisa?",
            "completion": "The Mona Lisa was painted by Leonardo da Vinci."
        },
        {
            "prompt": "Define machine learning.",
            "completion": "Machine learning is a subset of artificial intelligence focused on building systems that learn from data, improve performance over time, and make decisions without explicit programming."
        },
        {
            "prompt": "What is the boiling point of water?",
            "completion": "The boiling point of water is 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure."
        },
        {
            "prompt": "What is the atomic number of carbon?",
            "completion": "The atomic number of carbon is 6."
        }
    ]
    
    # Split into 10 train and 5 validation
    train_data = qa_pairs[:10]
    valid_data = qa_pairs[10:]
    return train_data, valid_data

def format_text(prompt, completion, format_type="alpaca"):
    """Formats prompt-completion pair into a single text block based on style."""
    if format_type == "alpaca":
        return f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{prompt}\n\n### Response:\n{completion}"
    elif format_type == "chatml":
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{completion}<|im_end|>"
    else:
        # Simple plain prompt-response format
        return f"Prompt: {prompt}\nResponse: {completion}"

def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for MLX QLoRA fine-tuning")
    parser.add_argument("--output_dir", type=str, default="data", help="Directory to save the formatted data files")
    parser.add_argument("--format", type=str, default="alpaca", choices=["alpaca", "chatml", "plain"], help="Formatting template to use")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Generating synthetic QA dataset...")
    train_data, valid_data = generate_synthetic_data()

    train_file = os.path.join(args.output_dir, "train.jsonl")
    valid_file = os.path.join(args.output_dir, "valid.jsonl")

    print(f"Writing train set to {train_file}...")
    with open(train_file, "w", encoding="utf-8") as f:
        for item in train_data:
            formatted_text = format_text(item["prompt"], item["completion"], format_type=args.format)
            f.write(json.dumps({"text": formatted_text}) + "\n")

    print(f"Writing validation set to {valid_file}...")
    with open(valid_file, "w", encoding="utf-8") as f:
        for item in valid_data:
            formatted_text = format_text(item["prompt"], item["completion"], format_type=args.format)
            f.write(json.dumps({"text": formatted_text}) + "\n")

    print("Data preparation complete!")
    print(f"Total training samples: {len(train_data)}")
    print(f"Total validation samples: {len(valid_data)}")
    print("\nExample formatted sample (Alpaca style):")
    print(format_text(train_data[0]["prompt"], train_data[0]["completion"], format_type=args.format))

if __name__ == "__main__":
    main()
