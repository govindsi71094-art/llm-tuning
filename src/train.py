import os
import sys
import subprocess

def check_files():
    """Checks if the required training data exists."""
    train_path = "data/train.jsonl"
    valid_path = "data/valid.jsonl"
    
    if not os.path.exists(train_path):
        print(f"Error: Training file not found at '{train_path}'.")
        print("Please run the data preparation script first:")
        print("  python data/prepare_data.py")
        sys.exit(1)
        
    print(f"Verified training file: {train_path}")
    if os.path.exists(valid_path):
        print(f"Verified validation file: {valid_path}")
    else:
        print("Warning: Validation file not found. Training will proceed without validation.")

def main():
    check_files()
    
    # Locate the python executable in the virtual environment
    venv_python = os.path.join(".venv", "bin", "python")
    if not os.path.exists(venv_python):
        print("Virtual environment Python not found. Running with system python...")
        python_cmd = sys.executable
    else:
        python_cmd = venv_python
        
    config_path = "src/config.yaml"
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at '{config_path}'")
        sys.exit(1)
        
    print("\n" + "="*50)
    print("Starting QLoRA Fine-tuning via Apple MLX-LM...")
    print(f"Python interpreter: {python_cmd}")
    print(f"Config: {config_path}")
    print("="*50 + "\n")
    
    cmd = [
        python_cmd,
        "-m", "mlx_lm", "lora",
        "--config", config_path
    ]
    
    try:
        # Run training command
        subprocess.run(cmd, check=True)
        print("\n" + "="*50)
        print("Training completed successfully!")
        print("Adapter weights are saved in the 'adapters/' directory.")
        print("You can now test inference using:")
        print("  python src/inference.py --prompt \"Your prompt here\"")
        print("="*50)
    except subprocess.CalledProcessError as e:
        print(f"\nError: Training command failed with exit code {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saved checkpoints can be found in 'adapters/'.")

if __name__ == "__main__":
    main()
