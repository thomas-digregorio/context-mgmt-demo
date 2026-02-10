
import numpy as np
import torch
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class NeedleConfig:
    context_length: int
    needle_depth: float # 0.0 to 1.0
    needle_value: int   # Token ID to retrieve
    vocab_size: int

class SyntheticDataGenerator:
    """
    Generates synthetic 'Needle in a Haystack' data.
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else 0
        
        # Define the needle template
        # "The special pass code is <NEEDLE>. Remember it."
        self.needle_prefix_tokens = tokenizer.encode("The special pass code is")
        self.needle_suffix_tokens = tokenizer.encode(" Remember it.")
        self.retrieval_question_tokens = tokenizer.encode("What is the special pass code?")

    def generate_batch(self, batch_size: int, config: NeedleConfig) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generates a batch of synthetic data.
        Returns:
            input_ids: (batch_size, context_length)
            labels: (batch_size, 1) - The correct needle token ID
        """
        input_ids = []
        labels = []

        for _ in range(batch_size):
            # 1. Generate random background text (haystack)
            # We subtract the length of needle components and question
            needle_len = len(self.needle_prefix_tokens) + 1 + len(self.needle_suffix_tokens)
            question_len = len(self.retrieval_question_tokens)
            
            ctx_len = config.context_length
            haystack_len = ctx_len - needle_len - question_len
            
            if haystack_len < 0:
                raise ValueError(f"Context length {ctx_len} is too short for the needle task.")

            # Random tokens for haystack
            haystack = np.random.randint(0, config.vocab_size, size=(haystack_len,))
            
            # 2. Insert Needle
            insert_pos = int(haystack_len * config.needle_depth)
            
            prefix = haystack[:insert_pos]
            suffix = haystack[insert_pos:]
            
            # Construct sequence: [Prefix] [Needle Sentence] [Suffix] [Question]
            # Needle Sentence: "The special pass code is <ID>. Remember it."
            
            # Note: We are dealing with token lists
            full_seq = np.concatenate([
                prefix,
                self.needle_prefix_tokens,
                [config.needle_value],
                self.needle_suffix_tokens,
                suffix,
                self.retrieval_question_tokens
            ])
            
            # Truncate or Pad if necessary (though calculation above should match exactly or be close)
            # If for some reason tokenization was weird, ensure we fit exact context length.
            # But here we are constructing by logic, so lengths should align if we assume 1 token = 1 ID.
            
            input_ids.append(torch.tensor(full_seq, dtype=torch.long))
            labels.append(torch.tensor([config.needle_value], dtype=torch.long))

        return torch.stack(input_ids), torch.stack(labels)

class DummyTokenizer:
    """Simple dummy tokenizer for testing generator independently."""
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
    
    def encode(self, text):
        # deterministically map some text to fake ids for testing
        return [hash(w) % self.vocab_size for w in text.split()]
    
    def decode(self, ids):
        return " ".join([str(i) for i in ids])

if __name__ == "__main__":
    # Test
    tokenizer = DummyTokenizer(vocab_size=100)
    gen = SyntheticDataGenerator(tokenizer)
    cfg = NeedleConfig(context_length=50, needle_depth=0.5, needle_value=42, vocab_size=100)
    inputs, targets = gen.generate_batch(2, cfg)
    print("Inputs shape:", inputs.shape)
    print("Targets:", targets)
