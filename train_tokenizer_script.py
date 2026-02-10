
import os
import yaml
from tokenizer.trainer import BPETokenizer

def train_tokenizer():
    # Load config
    with open("configs.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    corpus_path = config["paths"]["corpus"]
    vocab_size = config["tokenizer"]["vocab_size"]
    save_path = config["paths"]["tokenizer_path"]
    
    print(f"Loading corpus from {corpus_path}...")
    if not os.path.exists(corpus_path):
        print(f"Corpus not found at {corpus_path}. Please run data/sec_loader.py first.")
        # Fallback to run loader if needed, but better to fail loudly or just run it.
        # Let's assume it exists from previous step.
        return

    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # For demo speed, let's truncate text if it's huge, 
    # but SEC 10-K is usually manageable (few MB).
    # 200k chars is enough to learn a decent small BPE for a demo.
    text = text[:200_000] 
    print(f"Training BPE tokenizer on {len(text)} characters...")
    print(f"Target Vocab Size: {vocab_size}")

    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size, verbose=True)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer.save(save_path)
    print(f"Tokenizer saved to {save_path}")
    
    # Test
    sample = "The quick brown fox jumps over the lazy dog."
    ids = tokenizer.encode(sample)
    decoded = tokenizer.decode(ids)
    print(f"\nTest:\nOriginal: '{sample}'\nIDs: {ids}\nDecoded: '{decoded}'")

if __name__ == "__main__":
    train_tokenizer()
