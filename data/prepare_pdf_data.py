import os
import argparse
import json
import re
from pypdf import PdfReader

def extract_text_from_pdf(pdf_path):
    """Extracts and normalizes text from a PDF file page by page."""
    print(f"Reading PDF: {os.path.basename(pdf_path)}...")
    reader = PdfReader(pdf_path)
    full_text = []
    
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            # Basic page number stripping (optional but helpful)
            text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
            # Normalize whitespaces
            text = re.sub(r'[ \t]+', ' ', text)
            full_text.append(text)
            
    return "\n\n".join(full_text)

def clean_text(text):
    """Performs global text cleanup (standardizing newlines, removing duplicate whitespaces)."""
    # Replace three or more newlines with double newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove weird characters or non-printable ASCII if necessary (optional)
    return text.strip()

def chunk_text(text, chunk_size=4000, overlap=400):
    """Splits text into overlapping chunks of character size."""
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = min(start + chunk_size, text_len)
        
        # If we are not at the end of the text, try to split at a newline or space
        # to avoid breaking words in half
        if end < text_len:
            # Look backwards up to 300 characters for a clean break point
            break_chars = ['\n\n', '\n', '. ', ' ']
            found_break = False
            for bc in break_chars:
                pos = text.rfind(bc, end - 300, end)
                if pos != -1:
                    end = pos + len(bc)
                    found_break = True
                    break
            if not found_break:
                # Fallback to space
                pos = text.rfind(' ', end - 100, end)
                if pos != -1:
                    end = pos + 1
                    
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        # Move start point forward (offsetting by overlap)
        start = end - overlap
        if start >= text_len or end >= text_len:
            break
            
    return chunks

def format_chunk(chunk_text):
    """Formats a text chunk into a raw text entry for causal language modeling."""
    return chunk_text

def main():
    parser = argparse.ArgumentParser(description="Extract and chunk text from PDFs for MLX fine-tuning")
    parser.add_argument("--raw_dir", type=str, default="data/raw_data", help="Directory containing raw PDF files")
    parser.add_argument("--output_dir", type=str, default="data", help="Directory to save train.jsonl and valid.jsonl")
    parser.add_argument("--chunk_size", type=int, default=4000, help="Character size for each text chunk (~1000 tokens)")
    parser.add_argument("--overlap", type=int, default=400, help="Overlap size in characters between adjacent chunks")
    parser.add_argument("--split_ratio", type=float, default=0.8, help="Train split ratio (default: 0.8)")
    args = parser.parse_args()
    
    if not os.path.exists(args.raw_dir):
        print(f"Error: Raw data folder not found at '{args.raw_dir}'")
        return
        
    pdf_files = [os.path.join(args.raw_dir, f) for f in os.listdir(args.raw_dir) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print(f"No PDF files found in '{args.raw_dir}'")
        return
        
    print(f"Found {len(pdf_files)} PDF file(s). Starting extraction...")
    
    combined_text = ""
    for pdf in pdf_files:
        text = extract_text_from_pdf(pdf)
        combined_text += text + "\n\n"
        
    cleaned_text = clean_text(combined_text)
    print(f"Total extracted text length: {len(cleaned_text)} characters.")
    
    # Chunk the text
    chunks = chunk_text(cleaned_text, chunk_size=args.chunk_size, overlap=args.overlap)
    print(f"Generated {len(chunks)} overlapping text chunks.")
    
    if not chunks:
        print("No chunks generated. Check if the PDF files contain extractable text.")
        return
        
    # Split into train and validation
    split_idx = int(len(chunks) * args.split_ratio)
    # Ensure there is at least 1 validation chunk if there are multiple chunks
    if split_idx == len(chunks) and len(chunks) > 1:
        split_idx -= 1
        
    train_chunks = chunks[:split_idx]
    valid_chunks = chunks[split_idx:]
    
    # If validation is empty, duplicate the last train chunk to satisfy validation batch size
    # (Since batch size in config is 4, we actually need at least 4 chunks in validation to avoid MLX tuner error)
    # Let's check if validation has fewer than 4 items, and pad it if necessary
    min_validation_size = 4
    if len(valid_chunks) < min_validation_size:
        print(f"Warning: Validation set has only {len(valid_chunks)} chunks, padding to {min_validation_size} to satisfy MLX batch size.")
        # If train_chunks is large enough, move some to validation
        while len(valid_chunks) < min_validation_size and len(train_chunks) > 2:
            valid_chunks.insert(0, train_chunks.pop())
        # If still too small, duplicate the last chunk in validation to pad it
        while len(valid_chunks) < min_validation_size:
            valid_chunks.append(valid_chunks[-1] if valid_chunks else "Empty document text.")
            
    train_file = os.path.join(args.output_dir, "train.jsonl")
    valid_file = os.path.join(args.output_dir, "valid.jsonl")
    
    print(f"Writing {len(train_chunks)} train samples to {train_file}...")
    with open(train_file, "w", encoding="utf-8") as f:
        for chunk in train_chunks:
            formatted_text = format_chunk(chunk)
            f.write(json.dumps({"text": formatted_text}) + "\n")
            
    print(f"Writing {len(valid_chunks)} validation samples to {valid_file}...")
    with open(valid_file, "w", encoding="utf-8") as f:
        for chunk in valid_chunks:
            formatted_text = format_chunk(chunk)
            f.write(json.dumps({"text": formatted_text}) + "\n")
            
    print("PDF data preparation completed successfully!")

if __name__ == "__main__":
    main()
