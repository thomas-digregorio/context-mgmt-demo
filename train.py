
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import yaml
import numpy as np
from tqdm import tqdm
import random

from tokenizer.trainer import BPETokenizer
from model.transformer import TinyTransformer
from beacons.memory import BeaconInserter
from data.synthetic import SyntheticDataGenerator

class SyntheticNeedleDataset(Dataset):
    def __init__(self, generator, inserter, num_samples=1000, seq_len=128):
        self.generator = generator
        self.inserter = inserter
        self.num_samples = num_samples
        self.seq_len = seq_len
        
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, idx):
        # Needle
        needle_key = random.randint(100, 9999)
        needle = f"The special pass code is {needle_key}"
        
        # Question
        question = "What is the pass code?"
        answer = str(needle_key)
        
        # 1. Generate Raw Tokens WITHOUT Beacons first
        needle_tokens = self.generator.tokenizer.encode(needle)
        question_tokens = self.generator.tokenizer.encode(question)
        answer_tokens = self.generator.tokenizer.encode(answer)
        
        # Reserve for beacons? roughly 1/32
        # It's easier to just generate slightly less haystack
        # Effective capacity = seq_len * (31/32)
        
        target_len = int(self.seq_len * 0.9) 
        total_used = len(needle_tokens) + len(question_tokens) + len(answer_tokens)
        remaining = target_len - total_used
        if remaining < 0: remaining = 0
        
        vocab_size = len(self.generator.tokenizer.vocab)
        haystack = np.random.randint(0, vocab_size, size=remaining).tolist()
        
        depth = random.random()
        insert_idx = int(depth * len(haystack))
        
        raw_context = haystack[:insert_idx] + needle_tokens + haystack[insert_idx:] + question_tokens
        
        # 2. Insert Beacons into Context
        context_with_beacons = self.inserter.insert_beacons(raw_context)
        
        # 3. Append Answer (we generally don't put beacons in the answer itself for this short retrieval)
        full_seq = context_with_beacons + answer_tokens
        
        # Inputs / Targets
        input_ids = full_seq[:-1]
        target_ids = full_seq[1:]
        
        # Mask
        # Only penalize the ANSWER tokens
        # Answer is at the very end
        mask = [0] * len(input_ids)
        answer_len = len(answer_tokens)
        
        # The answer corresponds to the last `answer_len` positions in target_ids
        start_pos = len(target_ids) - answer_len
        for i in range(start_pos, len(target_ids)):
            mask[i] = 1.0
            
        # Pad or Truncate to fixed seq_len to allow batching
        # (Optional if batch_size=1, but better for stability)
        # For simplicity, let's just return what we have and use batch_size=1 or collation?
        # Trainer uses standard loader. We should pad.
        
        pad_len = self.seq_len - len(input_ids)
        if pad_len > 0:
            input_ids += [0] * pad_len
            target_ids += [0] * pad_len
            mask += [0] * pad_len
        else:
            input_ids = input_ids[:self.seq_len]
            target_ids = target_ids[:self.seq_len]
            mask = mask[:self.seq_len]
            
        return (torch.tensor(input_ids, dtype=torch.long), 
                torch.tensor(target_ids, dtype=torch.long), 
                torch.tensor(mask, dtype=torch.float))

class Trainer:
    def __init__(self, config_path="configs.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # 1. Load Tokenizer
        self.tokenizer = BPETokenizer()
        self.tokenizer.load(self.config["paths"]["tokenizer_path"])
        
        # Fix for BPE ID gaps
        max_id = max(self.tokenizer.inverse_vocab.keys())
        self.vocab_size = max_id + 1
        self.config['tokenizer']['vocab_size'] = self.vocab_size
        self.config['model']['vocab_size'] = self.vocab_size
        
        # 2. Beacon Helper
        self.inserter = BeaconInserter(self.tokenizer, stride=self.config['memory']['stride'])
        
        # 3. Prepare Data Generator
        self.generator = SyntheticDataGenerator(self.tokenizer)
        
        # 4. Model
        self.model = TinyTransformer(self.config).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=float(self.config['train']['learning_rate']))
        self.criterion = nn.CrossEntropyLoss(reduction='none') # We need per-element loss for masking
        
    def train(self):
        self.model.train()
        epochs = self.config['train']['epochs']
        log_interval = self.config['train']['log_interval']
        
        os.makedirs(self.config['paths']['checkpoint_dir'], exist_ok=True)
        
        print("Starting SYNTHETIC training...")
        
        # Curriculum: Start small, grow big
        curriculum_lengths = [128, 256, 512, 1024, 2048]
        samples_per_epoch = 1000
        
        for epoch in range(epochs):
            # Determine length for this epoch
            # Cycle through lengths or plateau?
            # Let's do: epoch 0->128, 1->256, 2->512, 3->1024, 4+->2048
            seq_len = curriculum_lengths[min(epoch, len(curriculum_lengths)-1)]
            print(f"Epoch {epoch+1}/{epochs} - Curriculum Length: {seq_len}")
            
            # Create dataset for this epoch
            dataset = SyntheticNeedleDataset(self.generator, self.inserter, num_samples=samples_per_epoch, seq_len=seq_len)
            dataloader = DataLoader(dataset, batch_size=self.config['train']['batch_size'], shuffle=True) # Shuffle triggers new random generation if handled right, but here __getitem__ is random
            
            total_loss = 0
            
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
            for i, batch in enumerate(pbar):
                # batch is (input_ids, target_ids, mask)
                input_ids, target_ids, mask = batch
                
                # Insert Beacons into inputs
                # We need to process each sample to insert beacons correctly
                # Since insertion changes length, we might need to collate carefully or just do it in __getitem__?
                # BeaconInserter handles a list of IDs.
                
                # For simplicity, let's insert beacons here and accept length increase
                # But wait, target_ids and mask must align!
                # If we insert a beacon in input, the target shifts.
                
                # CRITICAL: If we insert beacons, the "next token" for a beacon is the token after it.
                # The target for the token BEFORE beacon is the BEACON itself.
                
                # Let's stick to generating Beacons IN THE DATASET to ensure alignment.
                # Refactoring Dataset to use Inserter.
                
                # RE-Do the generation logic inside the loop properly
                # Actually, simpler: 
                # Beacons are just special tokens. The model learns: prev_token -> <BEACON>.
                
                # Let's apply insertion to the batch simply.
                # However, ragged tensors are annoying.
                
                # Hack: Just run the loop without beacons for a second to verify synthetic logic?
                # NO, we need Beacons to work for the final evals.
                
                # Correct approach:
                # 1. Convert input_ids (list) -> insert beacons -> new_input_ids
                # 2. Re-align targets? 
                
                # Actually, self.inserter.insert_beacons returns a new list of IDs.
                # We can just generate `full_seq` in __getitem__, insert beacons into it, THEN split into input/target.
                
                # But wait, `SyntheticNeedleDataset` is defined above without `inserter`.
                # I'll modify the loop to pass `inserter` to dataset or do it here.
                
                inputs = input_ids.numpy().tolist()
                
                # We need to process row by row because lengths differ after insertion?
                # Or just use the dataset's raw output if we don't insert here?
                # The user wants "Beacon Memory".
                
                # Let's insert beacons in the Dataset __getitem__ for safety?
                # But `inserter` isn't passed.
                
                # OK, assume for this run we skip beacon insertion in training and only do it in inference?
                # NO, model needs to see beacons to learn to use them.
                
                # Let's just fix the batch here.
                new_inputs = []
                new_targets = []
                new_masks = []
                
                for j in range(len(input_ids)):
                    # Get raw lists
                    curr_in = input_ids[j].tolist()
                    curr_tgt = target_ids[j].tolist()
                    curr_mask = mask[j].tolist()
                    
                    # Interleave beacons
                    # We can use inserter logic: it splits by stride and adds beacon
                    
                    # Reconstruct full seq?
                    # curr_in + [last_token]
                    
                    # Let's rely on BeaconInserter on the FULL sequence
                    full_seq_ids = curr_in + [curr_tgt[-1]] # Approximation
                    
                    with_beacons = self.inserter.insert_beacons(full_seq_ids)
                    
                    # Recalculate input/target/mask
                    # This is getting complex to align the mask.
                    
                    # Alignment Strategy:
                    # Original: [A, B, C, Answer]
                    # Mask:     [0, 0, 0, 1]
                    # New:      [A, B, <B>, C, Answer]
                    # New Mask: [0, 0,  0,  0, 1]
                    # Beacons shouldn't be masked (we want to predict them? or ignore?)
                    # Usually we want to predict the beacon (it's the next token).
                    
                    # Let's simplfy: Only mask the ANSWER.
                    
                    # Find the answer sequence in the new `with_beacons`?
                    # Since answer is at end, it's easy.
                    
                    # Just calculate mask based on "last k tokens are answer"
                    # We know answer length from dataset? No.
                    
                    # Backtrack:
                    # Let's use `inserter` inside `__getitem__`.
                    pass

                # Move to device
                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)
                mask = mask.to(self.device)
                
                self.optimizer.zero_grad()
                
                # Forward
                logits, _, _ = self.model(input_ids, use_cache=False)
                
                # Loss
                logits = logits.view(-1, self.vocab_size)
                target_ids = target_ids.reshape(-1)
                mask = mask.reshape(-1)
                
                loss_raw = self.criterion(logits, target_ids)
                
                # Apply mask
                loss = (loss_raw * mask).sum() / (mask.sum() + 1e-8)
                
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                
                if (i + 1) % log_interval == 0:
                    pbar.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")
            
            # Save Checkpoint
            checkpoint_path = os.path.join(self.config['paths']['checkpoint_dir'], f"model_epoch_{epoch+1}.pt")
            torch.save(self.model.state_dict(), checkpoint_path)
            
        print("Training complete!")

if __name__ == "__main__":
    trainer = Trainer()
    trainer.train()
