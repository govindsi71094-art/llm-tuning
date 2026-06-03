import argparse
import os
import sys
import subprocess

def main():
    parser = argparse.ArgumentParser(description="Fuse LoRA adapter weights back into the base model")
    parser.add_argument("--model", type=str, default="mlx-community/Llama-3.2-1B-Instruct-4bit", help="Hugging Face model ID or path to local base model")
    parser.add_argument("--adapter_path", type=str, default="adapters", help="Path to the directory containing saved LoRA adapters")
    parser.add_argument("--save_path", type=str, default="fused_model", help="Path to save the fused model")
    parser.add_argument("--de_quantize", action="store_true", help="De-quantize the model to float16 during fusion")
    args = parser.parse_args()

    # Check if adapter path exists
    if not os.path.exists(args.adapter_path) or not os.listdir(args.adapter_path):
        print(f"Error: Adapter path '{args.adapter_path}' does not exist or is empty.")
        print("You must run training first to generate adapter weights.")
        sys.exit(1)

    # Find the python interpreter in the virtual environment
    venv_python = os.path.join(".venv", "bin", "python")
    if not os.path.exists(venv_python):
        print("Virtual environment Python not found. Running with system python...")
        python_cmd = sys.executable
    else:
        python_cmd = venv_python

    print("\n" + "="*50)
    print("Fusing LoRA Adapters into Base Model...")
    print(f"Base model: {args.model}")
    print(f"Adapters: {args.adapter_path}")
    print(f"Save path: {args.save_path}")
    print("="*50 + "\n")

    cmd = [
        python_cmd,
        "-m", "mlx_lm", "fuse",
        "--model", args.model,
        "--adapter-path", args.adapter_path,
        "--save-path", args.save_path
    ]

    if args.de_quantize:
        cmd.append("--de-quantize")

    try:
        subprocess.run(cmd, check=True)
        print("\n" + "="*50)
        print("Fusion completed successfully!")
        print(f"Fused model is saved in: {args.save_path}")
        print("You can run inference using the fused model with:")
        print(f"  python src/inference.py --model {args.save_path} --format plain --prompt \"Your prompt here\"")
        print("="*50)
    except subprocess.CalledProcessError as e:
        print(f"\nError: Model fusion failed with exit code {e.returncode}")
        sys.exit(e.returncode)

if __name__ == "__main__":
    main()
