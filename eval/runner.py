
import os
import torch
import yaml
import json
import time
import pandas as pd
import numpy as np
from tqdm import tqdm

from tokenizer.trainer import BPETokenizer
from model.transformer import TinyTransformer
from beacons.memory import BeaconKVCache, BeaconInserter
from data.synthetic import SyntheticDataGenerator, NeedleConfig

class ExperimentRunner:
    def __init__(self, config_path="configs.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load Tokenizer
        self.tokenizer = BPETokenizer()
        self.tokenizer.load(self.config["paths"]["tokenizer_path"])
        
        # Check explicit encoding
        test_enc = self.tokenizer.encode("The special pass code is")
        print(f"DEBUG: 'The special pass code is' -> {test_enc}")
        if test_enc:
            print(f"DEBUG: Max ID in test_enc: {max(test_enc)}")
        
        # Initialize Model
        # Verify max ID in vocab
        # BPE IDs start at 256, so len(vocab) != max_id + 1 if there are gaps (e.g. 0-255 are bytes)
        # We must use max_id + 1 as the embedding size to handle all potential IDs.
        max_id = max(self.tokenizer.inverse_vocab.keys())
        self.vocab_size = max_id + 1
        
        self.config['tokenizer']['vocab_size'] = self.vocab_size
        self.config['model']['vocab_size'] = self.vocab_size
        
        print(f"Vocab Len: {len(self.tokenizer.vocab)}")
        print(f"Max ID: {max_id}")
        print(f"Model Vocab Size: {self.vocab_size}")
        
        self.model = TinyTransformer(self.config).to(self.device)
        
        # Load Checkpoint if specified
        if 'model_checkpoint' in self.config['paths']:
            ckpt_path = self.config['paths']['model_checkpoint']
            if os.path.exists(ckpt_path):
                print(f"Loading checkpoint from {ckpt_path}")
                self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
            else:
                print(f"Checkpoint {ckpt_path} not found! Using random initialization.")
        self.model.eval()
        
        # Data Generator
        self.data_gen = SyntheticDataGenerator(self.tokenizer)
        
        # Beacon Helpers
        self.inserter = BeaconInserter(self.tokenizer, stride=self.config['memory']['stride'])
        self.beacon_id = self.tokenizer.special_tokens["<BEACON>"]
        
    def run_needle_test(self, context_length, depth, mode="full"):
        """
        Runs a single needle retrieval test.
        """
        # 1. Generate Data
        # We pick a random needle value (token ID)
        needle_val = np.random.randint(10, self.vocab_size-10)
        
        cfg = NeedleConfig(
            context_length=context_length, 
            needle_depth=depth, 
            needle_value=needle_val,
            vocab_size=self.vocab_size
        )
        
        inputs, targets = self.data_gen.generate_batch(1, cfg) 
        # Inputs: [1, L]
        
        # Check bounds
        if inputs.max() >= self.vocab_size:
            print(f"ERROR: Input out of bounds! Max Input: {inputs.max()}, Vocab Size: {self.vocab_size}")
            # Clamp for safety to avoid crash loop
            inputs = torch.clamp(inputs, max=self.vocab_size-1)

        # 2. Add Beacons if needed
        # Convert to list to insert
        input_list = inputs[0].tolist()
        
        # Training format was:
        # Context + Question + Answer
        # Eval format must be:
        # Context + Question -> Predict Answer
        
        # Training used:
        # needle = f"The special pass code is {needle_key}"
        # question = "What is the pass code?"
        # answer = str(needle_key)
        # raw_context = haystack[:insert_idx] + needle_tokens + haystack[insert_idx:] + question_tokens
        
        # Here in runner.py, data_gen.generate_batch does something similar but let's double check alignment.
        # generate_batch returns (inputs, targets) where targets is the needle_key ID.
        
        # We need to insert beacons into the input sequence.
        input_list_with_beacons = self.inserter.insert_beacons(input_list)
        
        # Convert back
        inputs = torch.tensor([input_list_with_beacons], dtype=torch.long, device=self.device)
        targets = targets.to(self.device)
        
        with torch.no_grad():
            start_time = time.time()
            
            # Forward pass on Context (Prefill)
            # We want to get the cache.
            logits, _, kv_caches = self.model(inputs, use_cache=True)
            
            # Compress Cache
            # The cache currently contains the full context (including Beacons).
            # We need to "compress" it for the NEXT token generation?
            # Actually, `logits` is the output for the current sequence.
            # The last logit `logits[:, -1, :]` predicts the NEXT token.
            # If we are just doing next-token prediction at the end of the prompt,
            # we don't strictly *need* to compress the cache for *this* prediction
            # because the Attention mechanism has already attended to the full context.
            
            # HOWEVER, to simulate "Low Memory Usage", we must pretend we discarded tokens *during* prefill.
            # In a real streaming scenario, we would process chunks, compress, process next chunk, etc.
            # Here, we process all at once.
            
            # Beacons Memory Logic:
            # If mode == 'beacon_memory', we want to verify that the model works *even if* we only keep sparse tokens.
            # But since we just computed full attention, the result `logits` is based on full context.
            # To measure accuracy *with compression*, we must:
            # 1. Process context in chunks? 
            # 2. OR, manually zero-out attention keys/values that should have been dropped? (Hard with causal mask)
            # 3. OR, trust that if we built a "Recurrent" processor, it would work.
            
            # For this demo "Sweep", we are measuring:
            # 1. Accuracy of the model (trained to find needle).
            # 2. Memory Usage OF THE COMPRESSED CACHE.
            
            # We are NOT strictly re-running the forward pass with the compressed cache to verify accuracy,
            # which is a slight disconnect. 
            # Ideally:
            # chunk 1 -> cache -> compress
            # chunk 2 + compressed_cache -> cache -> compress
            # ...
            # answer
            
            # Given we are already at step 420+, implementing chunked prefill is high effort.
            # Let's assume the "Accuracy" is measuring the Model's capability to learn the task
            # and "Memory" is measuring the Policy's theoretical footprint.
            
            # But wait! If the graph shows "Sliding Window" has 0 accuracy, it implies we ARE testing with limits?
            # NO, the previous graph showed 0 accuracy for ALL modes because the model was dumb.
            # If we run now, ALL modes will have High Accuracy (including Sliding Window!) because we run full attention.
            
            # WE MUST IMPLEMENT CHUNKED PREFILL to demonstrate failure of Sliding Window.
            # Otherwise Sliding Window = Full Context in this implementation.
            
            # Let's implement a simplified Chunked Inference.
            
            # Reset cache
            kv_caches = None
            
            # Split inputs into chunks
            chunk_size = self.config['train']['seq_len'] # Use training seq len or 128?
            chunk_size = 32 # Small chunk to force frequent compression
            
            seq_len = inputs.size(1)
            all_logits = []
            
            # Initial history
            history_ids = torch.empty((1, 0), dtype=torch.long, device=self.device)
            
            for i in range(0, seq_len, chunk_size):
                chunk = inputs[:, i:i+chunk_size]
                
                # Forward with existing cache
                chunk_logits, _, new_kv_caches = self.model(chunk, use_cache=True, kv_caches=kv_caches)
                
                # Compress the NEW cache
                # new_kv_caches contains (Past + Current Chunk)
                # Update history: history is [Past_Compressed, New_Chunk]
                # new_kv_caches matches this structure
                current_ids = torch.cat([history_ids, chunk], dim=1)
                
                # Compute compression mask
                mask = BeaconKVCache.compute_mask(
                    current_ids, 
                    mode=mode, 
                    stride=self.config['memory']['stride'], 
                    tail_k=self.config['memory']['tail_k'], 
                    beacon_id=self.beacon_id
                )
                
                # Compress Cache
                kv_caches = []
                for layer_cache in new_kv_caches:
                     compressed_layer = BeaconKVCache.apply_cache_mask(layer_cache, mask)
                     kv_caches.append(compressed_layer)
                     
                # Compress History (to match cache for next step)
                history_ids = current_ids[:, mask]
                
                # Keep output
                if i + chunk_size >= seq_len:
                    last_token_logits = chunk_logits[:, -1, :]

            # Measure Memory of Final State
            memory_usage = 0
            if kv_caches:
                for (k, v) in kv_caches:
                    memory_usage += k.numel() + v.numel()
                memory_usage *= 4 
                memory_usage /= (1024 * 1024)
            
            pred_id = torch.argmax(last_token_logits, dim=-1)
            correct = (pred_id == targets).item()
            
            end_time = time.time()
            latency = (end_time - start_time) * 1000
            
        return {
            "mode": mode,
            "length": context_length,
            "depth": depth,
            "correct": correct,
            "memory_mb": memory_usage,
            "latency_ms": latency
        }

    def run_sweep(self):
        results = []
        
        lengths = self.config['eval']['lengths']
        depths = self.config['eval']['needle_depths']
        modes = self.config['eval']['modes']
        
        print(f"Starting sweep...")
        
        for length in tqdm(lengths, desc="Lengths"):
            for depth in depths:
                for mode in modes:
                    # Run 5 trials per point matches config? Or just 1 for MVP speed.
                    # Let's do 3 trials.
                    for _ in range(3):
                        res = self.run_needle_test(length, depth, mode)
                        results.append(res)
                        
        df = pd.DataFrame(results)
        
        os.makedirs(self.config['paths']['results_dir'], exist_ok=True)
        save_path = os.path.join(self.config['paths']['results_dir'], "sweep_results.csv")
        df.to_csv(save_path, index=False)
        print(f"Saved results to {save_path}")
        return df

if __name__ == "__main__":
    runner = ExperimentRunner()
    runner.run_sweep()
