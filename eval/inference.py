
import torch
import yaml
import os
import time
from model.transformer import TinyTransformer
from tokenizer.trainer import BPETokenizer
from beacons.memory import BeaconInserter, BeaconKVCache

class InferenceEngine:
    def __init__(self, config_path="configs.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load Tokenizer
        self.tokenizer = BPETokenizer()
        self.tokenizer.load(self.config["paths"]["tokenizer_path"])
        max_id = max(self.tokenizer.inverse_vocab.keys())
        self.vocab_size = max_id + 1
        self.config['tokenizer']['vocab_size'] = self.vocab_size
        self.config['model']['vocab_size'] = self.vocab_size
        
        # Load Model
        self.model = TinyTransformer(self.config).to(self.device)
        
        # Checkpoint
        if 'model_checkpoint' in self.config['paths']:
            ckpt_path = self.config['paths']['model_checkpoint']
            if os.path.exists(ckpt_path):
                print(f"Loading checkpoint from {ckpt_path}")
                self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
            else:
                print(f"Checkpoint {ckpt_path} not found! Using random initialization.")
        self.model.eval()
        
        # Helpers
        self.inserter = BeaconInserter(self.tokenizer, stride=self.config['memory']['stride'])
        self.beacon_id = self.tokenizer.special_tokens.get("<BEACON>")

    def generate(self, prompt, max_new_tokens=50, mode="full_context"):
        """
        Generates text from a prompt given a memory mode.
        """
        # Encode
        input_ids = self.tokenizer.encode(prompt)
        
        # Insert Beacons (always insert, memory policy decides usage)
        input_ids = self.inserter.insert_beacons(input_ids)
        
        # To Tensor
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        # Generation Loop
        generated = []
        
        # We need a stateful generation loop to simulate memory
        # Or just use the model's forward
        
        curr_input = input_tensor
        past_key_values = None
        
        # History tracking for Beacon Compression
        history_ids = torch.empty((1, 0), dtype=torch.long, device=self.device)
        
        # Prefill first
        # We process the whole prompt as one chunk?
        # Or chunk it to force compression?
        # For simplicity in demo, let's process prompt as one chunk then compress.
        
        with torch.no_grad():
            output = self.model(curr_input, use_cache=True)
            logits, _, past_key_values = output
            
            # Compress the prefill cache
            current_ids = torch.cat([history_ids, curr_input], dim=1)
            mask = BeaconKVCache.compute_mask(
                current_ids, 
                mode=mode, 
                stride=self.config['memory']['stride'], 
                tail_k=self.config['memory']['tail_k'], 
                beacon_id=self.beacon_id
            )
            
            # Compress logic here... consistent with runner
            compressed_kv = []
            if past_key_values:
                for layer_cache in past_key_values:
                    comp = BeaconKVCache.apply_cache_mask(layer_cache, mask)
                    compressed_kv.append(comp)
            past_key_values = compressed_kv
            
            # Update history to keep only what's in cache (conceptually)
            # Actually, history_ids tracks FULL history or partial? 
            # compress_mask needs full IDs relative to cache? 
            # The mask returned is relative to `current_ids`.
            # We need to keep `current_ids[mask]` as the new history base.
            history_ids = current_ids[:, mask]

            # Get last token
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
            generated.append(next_token.item())
            
            curr_input = next_token
            
            # Generation Loop
            for _ in range(max_new_tokens):
                output = self.model(curr_input, use_cache=True, kv_caches=past_key_values)
                logits, _, new_kv = output
                
                # Append to history
                current_ids = torch.cat([history_ids, curr_input], dim=1)
                
                # Compress new cache??
                # Standard generation usually appends 1 token.
                # Do we compress every step? Yes, for sliding window.
                
                mask = BeaconKVCache.compute_mask(
                    current_ids, 
                    mode=mode, 
                    stride=self.config['memory']['stride'], 
                    tail_k=self.config['memory']['tail_k'], 
                    beacon_id=self.beacon_id
                )
                
                compressed_kv = []
                if new_kv:
                    for layer_cache in new_kv:
                        comp = BeaconKVCache.apply_cache_mask(layer_cache, mask)
                        compressed_kv.append(comp)
                past_key_values = compressed_kv
                history_ids = current_ids[:, mask]
                
                next_token_logits = logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
                
                generated.append(next_token.item())
                curr_input = next_token
                
                if next_token.item() == self.tokenizer.special_tokens.get("<EOS>", 99999):
                    break
        
        return self.tokenizer.decode(generated)

