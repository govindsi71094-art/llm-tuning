import argparse
import os
import sys
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

def format_prompt(prompt_text, format_type="alpaca", tokenizer=None):
    """Formats the prompt to match the template used during training."""
    if format_type == "alpaca":
        return f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{prompt_text}\n\n### Response:\n"
    elif format_type == "chatml":
        return f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
    elif format_type == "model_chat" and tokenizer is not None:
        # Use the base model's native chat template
        messages = [{"role": "user", "content": prompt_text}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        # Plain/fallback prompt
        return prompt_text

def main():
    parser = argparse.ArgumentParser(description="Inference script for fine-tuned MLX models")
    parser.add_argument("--model", type=str, default="mlx-community/Llama-3.2-1B-Instruct-4bit", help="Hugging Face model ID or path to local model")
    parser.add_argument("--adapter_path", type=str, default="adapters", help="Path to the directory containing saved LoRA adapters")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt to generate text for (if omitted, interactive mode will start)")
    parser.add_argument("--format", type=str, default="alpaca", choices=["alpaca", "chatml", "model_chat", "plain"], help="Formatting template matching training data")
    parser.add_argument("--max_tokens", type=int, default=150, help="Maximum number of tokens to generate")
    parser.add_argument("--temp", type=float, default=0.7, help="Sampling temperature")
    args = parser.parse_args()

    # Verify if adapter exists, warn if not
    use_adapter = True
    if not args.adapter_path:
        use_adapter = False
    elif not os.path.exists(args.adapter_path) or not os.listdir(args.adapter_path):
        print(f"Warning: Adapter path '{args.adapter_path}' is empty or does not exist.")
        print("Loading the model WITHOUT adapters.")
        use_adapter = False

    print("\n" + "="*50)
    print("Loading model and tokenizer...")
    print(f"Base model: {args.model}")
    if use_adapter:
        print(f"LoRA adapters: {args.adapter_path}")
    print("="*50 + "\n")

    try:
        if use_adapter:
            model, tokenizer = load(args.model, adapter_path=args.adapter_path)
        else:
            model, tokenizer = load(args.model)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure you are connected to the internet to download the model from Hugging Face, or specify a valid local path.")
        sys.exit(1)

    print("Model loaded successfully.\n")

    def run_generation(prompt_text):
        formatted = format_prompt(prompt_text, format_type=args.format, tokenizer=tokenizer)
        print(f"--- Prompt Sent to Model ---\n{formatted}")
        print("--- Model Response ---")
        sampler = make_sampler(temp=args.temp)
        # Run generation
        # mlx_lm.generate prints the response in real-time when verbose=True
        generate(
            model,
            tokenizer,
            prompt=formatted,
            max_tokens=args.max_tokens,
            sampler=sampler,
            verbose=True
        )
        print("\n" + "-"*30 + "\n")

    if args.prompt:
        # Single generation
        run_generation(args.prompt)
    else:
        # Interactive mode
        print("Starting interactive generation mode (type 'exit' or 'quit' to stop)...")
        while True:
            try:
                user_input = input("Prompt >>> ")
                if user_input.strip().lower() in ["exit", "quit"]:
                    break
                if not user_input.strip():
                    continue
                run_generation(user_input)
            except KeyboardInterrupt:
                print("\nExiting...")
                break

if __name__ == "__main__":
    main()
