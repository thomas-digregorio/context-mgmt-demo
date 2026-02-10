
import torch

class BeaconKVCache:
    """
    Manages the KV cache for the Beacon system.
    Modes:
      - 'full': Keep all history (standard transformer).
      - 'sliding': Keep only the last K tokens.
      - 'beacon': Keep beacons + tail.
    """
    def __init__(self, mode='full', stride=32, tail_k=64, beacon_token_id=None):
        self.mode = mode
        self.stride = stride
        self.tail_k = tail_k
        self.beacon_token_id = beacon_token_id # Required for 'beacon' mode to identify beacon positions if we track by ID
        # Alternatively, we track insertions explicitly.
        
        # Cache structure: List of (K, V) per layer.
        # But since we are modifying the model's forward to return new_kv_cache, 
        # we might just provide a utility to *compress* the cache returned by the model.
        pass

    @staticmethod
    def compute_mask(input_ids, mode, stride=32, tail_k=64, beacon_id=None):
        """
        Computes the boolean mask of tokens to keep.
        """
        if input_ids is None:
            return None
            
        B, L = input_ids.shape
        device = input_ids.device
        
        if mode == 'full_context' or mode == 'full':
            return torch.ones(L, dtype=torch.bool, device=device)
            
        elif mode == 'sliding_window' or mode == 'sliding':
            indices = torch.arange(L, device=device)
            return (indices >= (L - tail_k))
        
        elif mode == 'beacon_memory' or mode == 'beacon':
            if beacon_id is None:
                # Fallback
                indices = torch.arange(L, device=device)
                return (indices >= (L - tail_k))
            
            is_beacon = (input_ids == beacon_id) # [B, L]
            # Handle batch? Assume B=1 or broadcast
            mask_beacon = is_beacon[0] if B==1 else is_beacon.any(dim=0) # simplified
            
            indices = torch.arange(L, device=device)
            is_tail = (indices >= (L - tail_k))
            
            return mask_beacon | is_tail
            
        return torch.ones(L, dtype=torch.bool, device=device)

    @staticmethod
    def apply_cache_mask(kv_cache, mask):
        """
        Applies mask to KV cache.
        """
        if kv_cache is None: return None
        if mask is None: return kv_cache
        
        k, v = kv_cache
        # k: [B, H, L, D]
        # mask: [L]
        
        # Check integrity
        if k.shape[2] != mask.shape[0]:
            # This happens if we have a mismatch. 
            # For now, print warning and return tail?
            # Or assume mask was computed on aligned inputs.
            # print(f"WARNING: Cache size {k.shape[2]} != Mask size {mask.shape[0]}")
            pass
            
        k_new = k[:, :, mask, :]
        v_new = v[:, :, mask, :]
        return (k_new, v_new)

    @staticmethod
    def compress_cache(kv_cache, mode, stride=32, tail_k=64, input_ids=None, beacon_id=None):
        """
        Legacy wrapper.
        """
        if kv_cache is None: return None
        k, v = kv_cache
        
        # If input_ids not provided, we can't do beacon logic effectively unless passed elsewhere
        # But we need input_ids for mask
        
        mask = BeaconKVCache.compute_mask(input_ids, mode, stride, tail_k, beacon_id)
        return BeaconKVCache.apply_cache_mask(kv_cache, mask)

class BeaconInserter:
    """
    Helper to insert beacon tokens into text/ids.
    """
    def __init__(self, tokenizer, stride=32):
        self.tokenizer = tokenizer
        self.stride = stride
        self.beacon_id = tokenizer.special_tokens.get("<BEACON>")
        
    def insert_beacons(self, ids):
        # Insert a beacon every 'stride' tokens *excluding* other beacons?
        # Or just fixed intervals.
        # Fixed intervals of original text.
        
        if self.beacon_id is None:
            raise ValueError("Tokenizer does not have <BEACON> token.")
            
        new_ids = []
        for i, token in enumerate(ids):
            new_ids.append(token)
            if (i + 1) % self.stride == 0:
                new_ids.append(self.beacon_id)
        
        return new_ids
