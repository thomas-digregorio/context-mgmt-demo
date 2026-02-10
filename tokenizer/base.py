
import json
import os
import regex as re

class Tokenizer:
    def __init__(self):
        self.vocab = {} # token -> id
        self.merges = {} # (p0, p1) -> new_id
        self.special_tokens = {} # token -> id
        self.inverse_vocab = {} # id -> token
        self.pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def train(self, text, vocab_size, verbose=False):
        raise NotImplementedError

    def encode(self, text):
        raise NotImplementedError
    
    def decode(self, ids):
        raise NotImplementedError
    
    def save(self, path):
        data = {
            "vocab": self.vocab,
            "merges": [" ".join(str(i) for i in p) for p in self.merges.keys()], # Store tuple as "p0 p1"
            "special_tokens": self.special_tokens
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            
    def load(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.vocab = data['vocab']
        self.special_tokens = data['special_tokens']
        # Reconstruct merges
        self.merges = {}
        for i, line in enumerate(data['merges']):
            p0, p1 = map(int, line.split(" "))
            # Merge IDs start at 256
            self.merges[(p0, p1)] = 256 + i
            
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
