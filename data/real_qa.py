
import os
import torch
import random

class RealQADataSampler:
    """
    Samples QA tasks from real text (e.g., SEC corpus).
    Simple approach: Cloze-style or next-token prediction focused on named entities or numbers.
    """
    def __init__(self, tokenizer, data_path, max_seq_len=2048):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.data_path = data_path
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found at {data_path}")
            
        with open(data_path, "r", encoding="utf-8") as f:
            self.full_text = f.read()
            
        # Encode the full text once (cache this if large)
        # For huge files, we'd want to stream/map, but for MVP fit in memory
        self.full_ids = tokenizer.encode(self.full_text)
        self.total_tokens = len(self.full_ids)

    def sample_batch(self, batch_size, context_length):
        """
        Samples random chunks of text.
        Task: Predict the NEXT token after the context.
        """
        input_ids = []
        labels = []
        
        for _ in range(batch_size):
            # Pick a random start point
            if self.total_tokens <= context_length + 1:
                # Fallback purely for robustness on tiny corpus
                start_idx = 0
            else:
                start_idx = random.randint(0, self.total_tokens - context_length - 1)
            
            chunk = self.full_ids[start_idx : start_idx + context_length]
            target = self.full_ids[start_idx + context_length]
            
            input_ids.append(torch.tensor(chunk, dtype=torch.long))
            labels.append(torch.tensor([target], dtype=torch.long))
            
        return torch.stack(input_ids), torch.stack(labels)

if __name__ == "__main__":
    # Mock tokenizer
    class MockTok:
        def encode(self, s): return [ord(c) % 100 for c in s]
        
    sampler = RealQADataSampler(MockTok(), "data/sec_corpus_10k.txt") # Expects file to exist
    inp, tgt = sampler.sample_batch(2, 64)
    print(inp.shape, tgt.shape)
