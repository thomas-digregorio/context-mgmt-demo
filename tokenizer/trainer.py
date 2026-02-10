
import regex as re
import os
from .base import Tokenizer
from collections import Counter

class BPETokenizer(Tokenizer):
    def __init__(self):
        super().__init__()
        
    def train(self, text, vocab_size, verbose=True):
        # 1. Pre-tokenize
        if verbose: print("Pre-tokenizing...")
        tokens = re.findall(self.pattern, text)
        # Convert to bytes for byte-level BPE
        tokens = [t.encode('utf-8') for t in tokens]
        
        # Initial vocabulary: all unique bytes
        vocab = {idx: bytes([idx]) for idx in range(256)}
        ids = list(range(256))
        
        # Map tokens to list of integers
        # Optimize: represent corpus as list of lists of ints
        # But for MVP on small corpus, we can just cat everything? 
        # Better: keep statistics of pairs.
        
        # Simple/Naive BPE loop for demonstration
        # Convert all tokens to integer lists
        if verbose: print("Converting to initial IDs...")
        token_ids = [[b for b in t] for t in tokens]
        
        # Iteratively merge
        num_merges = vocab_size - 256
        if verbose: print(f"Training BPE for {num_merges} merges...")
        
        # To make this efficient enough for a demo, we count pairs
        for i in range(num_merges):
            stats = Counter()
            for chunk in token_ids:
                for pair in zip(chunk, chunk[1:]):
                    stats[pair] += 1
            
            if not stats:
                break
                
            best_pair = stats.most_common(1)[0][0]
            new_id = 256 + i
            
            # Update vocab
            vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
            self.merges[best_pair] = new_id
            
            # Update tokens
            # This is the slow part in Python.
            # Fast way:
            new_token_ids = []
            for chunk in token_ids:
                new_chunk = []
                j = 0
                while j < len(chunk):
                    if j < len(chunk) - 1 and chunk[j] == best_pair[0] and chunk[j+1] == best_pair[1]:
                        new_chunk.append(new_id)
                        j += 2
                    else:
                        new_chunk.append(chunk[j])
                        j += 1
                new_token_ids.append(new_chunk)
            token_ids = new_token_ids
            
            if verbose and i % 100 == 0:
                print(f"Merge {i}/{num_merges}: {best_pair} -> {new_id} ({stats[best_pair]} occurences)")

        # Finalize
        # We want self.vocab to be token(str) -> id(int)
        # And self.inverse_vocab to be id(int) -> token(str)
        self.vocab = {}
        self.inverse_vocab = {}
        
        for idx, b_token in vocab.items():
            s_token = b_token.decode('utf-8', errors='replace')
            self.vocab[s_token] = idx
            self.inverse_vocab[idx] = s_token
        
        # Add special tokens
        special_start = len(vocab)
        specials = ["<PAD>", "<BOS>", "<EOS>", "<BEACON>"]
        for j, sp in enumerate(specials):
            idx = special_start + j
            self.vocab[sp] = idx
            self.inverse_vocab[idx] = sp
            self.special_tokens[sp] = idx
            
        self.pad_token_id = self.special_tokens["<PAD>"]

    def encode(self, text):
        # 1. Pre-tokenize
        tokens = re.findall(self.pattern, text)
        tokens_bytes = [t.encode('utf-8') for t in tokens]
        
        ids = []
        for t in tokens_bytes:
            # simple simulation of applying merges
            # In a real efficient implementation, we'd use a trie or the merge list order
            # Here keeping it simple: greedy application might differ from training order if not careful
            # Correct way: Apply merges in order they were learned.
            
            chunk = list(t)
            while True:
                # Find the lowest index merge that applies?
                # Actually, standard BPE applies merges in order of priority (which is creation order here)
                # But searching for 'which merge applies next' is slow.
                # Optimized approach:
                # Iterate through our known merges in order? No, that's O(M).
                # Common approach: greedy left-to-right specific.
                
                # Let's do the "repeatedly find best pair" approach for correctness 
                # even if slow for inference in Python.
                
                min_rank = float('inf')
                best_pair = None
                best_idx = -1
                
                # Check all adjacent pairs
                for i in range(len(chunk) - 1):
                    pair = (chunk[i], chunk[i+1])
                    if pair in self.merges:
                        # Rank is the 'id' (since we assigned them sequentially)
                        rank = self.merges[pair]
                        if rank < min_rank:
                            min_rank = rank
                            best_pair = pair
                            best_idx = i
                
                if best_pair is None:
                    break
                    
                # Apply merge
                new_id = self.merges[best_pair]
                chunk = chunk[:best_idx] + [new_id] + chunk[best_idx+2:]
                
            ids.extend(chunk)
            
        return ids

    def decode(self, ids):
        # ids -> string
        out = []
        for i in ids:
            if i in self.inverse_vocab:
                val = self.inverse_vocab[i]
                out.append(val)
        return "".join(out)
