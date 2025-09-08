import torch
import torch.nn as nn
from torch.nn import functional as F
import os
import time
# --- Added for optimized data loading ---
import numpy as np
import json
# -----------------------------------------

# --- Hyperparameters ---
# Data and Training Params
block_size = 4096      # The maximum context length the model can see
chunk_size = 256       # The local chunk size for the attention mechanism
batch_size = 8
max_epochs = 1
learning_rate = 3e-4
eval_interval = 500
device = 'cuda' if torch.cuda.is_available() else 'cpu'
CHECKPOINT_PATH = 'res_card_passing_model.pth' # Renamed checkpoint file

# Model Architecture Params
n_embed = 384          # The core embedding dimension
n_layer = 6            # Number of transformer blocks
n_head = 8             # Number of heads in the 'Card Passing' layer

### RES ### - New parameter for the Rolling Embedding Space
n_levels = 9           # Number of embedding spaces (Level 0, 1, 2, 3)

torch.manual_seed(1337)

# --- 1. Data Loading (Optimized for Large Files) ---

# Define file paths for the original dataset and the new cache files
DATA_FILE_PATH = r"E:\MyAIExperiments\PotatoLMV2\dataset\train (1).txt"
VOCAB_CACHE_PATH = 'vocab.json'
DATA_CACHE_PATH = 'data_cache.bin'

# Use a data type that can hold all vocab indices. uint16 is good for up to 65,535.
TOKEN_DTYPE = np.uint16 

try:
    # --- Vocabulary and Tokenizer Setup ---
    # Load vocabulary from cache if it exists, otherwise build it from the dataset
    if os.path.exists(VOCAB_CACHE_PATH):
        print("Loading cached vocabulary...")
        with open(VOCAB_CACHE_PATH, 'r', encoding='utf-8') as f:
            chars = json.load(f)
    else:
        print("Vocabulary cache not found. Building from scratch (this may take a while for large files)...")
        char_set = set()
        with open(DATA_FILE_PATH, 'r', encoding='utf-8') as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                char_set.update(chunk)
        chars = sorted(list(char_set))
        with open(VOCAB_CACHE_PATH, 'w', encoding='utf-8') as f:
            json.dump(chars, f)
        print(f"Vocabulary built and saved to {VOCAB_CACHE_PATH}")

    vocab_size = len(chars)
    if vocab_size > np.iinfo(TOKEN_DTYPE).max:
        print(f"Warning: Vocab size ({vocab_size}) exceeds max for {TOKEN_DTYPE.__name__} ({np.iinfo(TOKEN_DTYPE).max}). Consider a larger TOKEN_DTYPE like np.int32.")

    stoi = { ch:i for i,ch in enumerate(chars) }
    itos = { i:ch for i,ch in enumerate(chars) }
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    # --- Memory-Mapped Data Tensor Setup ---
    if not os.path.exists(DATA_CACHE_PATH):
        print(f"Token cache '{DATA_CACHE_PATH}' not found. Creating it now (this can be slow)...")
        print("Pass 1/2: Counting tokens...")
        num_tokens = 0
        with open(DATA_FILE_PATH, 'r', encoding='utf-8') as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                num_tokens += len(chunk)
        print(f"Dataset has {num_tokens} tokens.")
        data_mm = np.memmap(DATA_CACHE_PATH, dtype=TOKEN_DTYPE, mode='w+', shape=(num_tokens,))
        print("Pass 2/2: Tokenizing and writing to cache...")
        token_idx = 0
        with open(DATA_FILE_PATH, 'r', encoding='utf-8') as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                encoded_chunk = np.array(encode(chunk), dtype=TOKEN_DTYPE)
                data_mm[token_idx : token_idx + len(encoded_chunk)] = encoded_chunk
                token_idx += len(encoded_chunk)
        data_mm.flush()
        print("Token cache created successfully.")

    # --- CRITICAL CHANGE HERE ---
    # Keep 'data' as a NumPy memmap array. DO NOT convert the whole thing to a PyTorch tensor.
    # This ensures the ~21B tokens stay on disk and are not loaded into RAM.
    print(f"Opening data as a memory-mapped NumPy array: {DATA_CACHE_PATH}")
    data = np.memmap(DATA_CACHE_PATH, dtype=TOKEN_DTYPE, mode='r')
    print(f"Data source ready with {len(data)} tokens.")

except FileNotFoundError:
    print(f"Error: '{DATA_FILE_PATH}' not found. Please create this file with your training data."); exit()

# --- CRITICAL CHANGE HERE ---
def get_batch():
    # 1. Get random starting indices
    ix = torch.randint(len(data) - block_size, (batch_size,))
    
    # 2. Slice the NumPy memmap array. This is fast and memory-efficient.
    #    It loads *only the requested batch* into RAM as NumPy arrays.
    #    The .astype(np.int64) is important because nn.Embedding expects LongTensor indices.
    x_np = [data[i:i+block_size].astype(np.int64) for i in ix]
    y_np = [data[i+1:i+block_size+1].astype(np.int64) for i in ix]
    
    # 3. Stack the small NumPy arrays and convert the final batch to PyTorch tensors.
    x = torch.stack([torch.from_numpy(s) for s in x_np])
    y = torch.stack([torch.from_numpy(s) for s in y_np])
    
    # 4. Move the batch to the GPU/CPU.
    return x.to(device), y.to(device)

# --- 2. Model Architecture Components ---

class RotaryPositionalEmbeddings(nn.Module):
    def __init__(self, dim, max_seq_len=block_size):
        super().__init__()
        assert dim % 2 == 0
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len, device=inv_freq.device).type_as(inv_freq)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, :, :])
        self.register_buffer("sin_cached", freqs.sin()[None, :, :])

    def forward(self, x):
        seq_len = x.shape[1]
        cos = self.cos_cached[:, :seq_len, ...]; sin = self.sin_cached[:, :seq_len, ...]
        x1 = x[..., 0::2]; x2 = x[..., 1::2]
        rotated_x = torch.cat(((-x2 * sin) + (x1 * cos), (x1 * sin) + (x2 * cos)), dim=-1)
        return rotated_x

class ChunkedMultiHeadCardPassingLayer(nn.Module):
    # This class is taken directly from your provided code. It remains unchanged.
    def __init__(self, num_heads, embedding_dim, local_chunk_size):
        super().__init__()
        assert embedding_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads
        self.chunk_size = local_chunk_size
        
        self.mark_net = nn.Linear(embedding_dim, embedding_dim)
        self.gate_net = nn.Linear(embedding_dim, embedding_dim)
        self.card_norm = nn.LayerNorm(self.head_size)
        self.carry_norm = nn.LayerNorm(self.head_size)

        self.head_output_net = nn.Sequential(
            nn.Linear(self.head_size * 2, self.head_size * 2),
            nn.GELU(),
            nn.Linear(self.head_size * 2, self.head_size)
        )
        self.proj = nn.Linear(embedding_dim, embedding_dim)
        self.ln = nn.LayerNorm(embedding_dim)

        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        assert T % self.chunk_size == 0, "Sequence length must be divisible by chunk size"
        num_chunks = T // self.chunk_size
        H = self.num_heads
        D = self.head_size

        potential_marks = self.mark_net(x)
        gates = torch.sigmoid(self.gate_net(x))
        
        def reshape_for_chunks(tensor):
            return tensor.view(B, num_chunks, self.chunk_size, H, D).permute(0, 3, 1, 2, 4)

        x_heads = reshape_for_chunks(x)
        potential_marks = reshape_for_chunks(potential_marks)
        gates = reshape_for_chunks(gates)
        
        gated_marks = gates * potential_marks
        local_cumulative_marks = torch.cumsum(gated_marks, dim=3)
        chunk_sums = local_cumulative_marks[:, :, :, -1, :].clone()
        
        initial_carry = torch.zeros(B, H, 1, D, device=x.device, dtype=x.dtype)
        carry_values_intermediate = torch.cumsum(chunk_sums, dim=2)
        carries_for_each_chunk = torch.cat([initial_carry, carry_values_intermediate[:, :, :-1, :]], dim=2)

        normalized_carries = self.carry_norm(carries_for_each_chunk).unsqueeze(3)
        marks_with_carry = local_cumulative_marks + normalized_carries
        
        initial_card = normalized_carries
        cards_passed_local = torch.cat([initial_card, marks_with_carry[:, :, :, :-1, :]], dim=3)
        cards_passed = self.card_norm(cards_passed_local)

        combined_head_info = torch.cat([x_heads, cards_passed], dim=-1)
        head_output = self.head_output_net(combined_head_info)

        out = head_output.permute(0, 2, 3, 1, 4).contiguous().view(B, T, C)
        out = self.proj(out)
        out = self.ln(out)
        return x + out

### RES ### - This is the new, combined model architecture
class RES_CardPassingModel(nn.Module):
    def __init__(self):
        super().__init__()
        # --- Base Components ---
        self.base_token_embeddings = nn.Embedding(vocab_size, n_embed)
        self.rope = RotaryPositionalEmbeddings(n_embed)
        
        # --- RES: Novel Components ---
        # The "rollers" - n_levels-1 because Level 0 is the identity transform (the base embedding itself)
        self.transformation_ops = nn.ModuleList(
            [nn.Linear(n_embed, n_embed, bias=False) for _ in range(n_levels - 1)]
        )

        # The Abstraction Level Controller (operates on base embeddings)
        self.controller = nn.Sequential(
            nn.Linear(n_embed, n_embed // 2),
            nn.ReLU(),
            nn.Linear(n_embed // 2, n_levels)
        )

        # --- Main Transformer Body ---
        self.blocks = nn.ModuleList([ChunkedMultiHeadCardPassingLayer(
            num_heads=n_head, 
            embedding_dim=n_embed,
            local_chunk_size=chunk_size
        ) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # 1. Get Base Embeddings
        base_emb = self.base_token_embeddings(idx) # (B, T, n_embed)

        # --- RES: Core Logic Begins ---
        # 2. Controller predicts abstraction weights from the base embeddings
        abstraction_logits = self.controller(base_emb) # (B, T, n_levels)
        abstraction_weights = F.softmax(abstraction_logits, dim=-1) # (B, T, n_levels)

        # 3. Generate all rolled embeddings
        rolled_embeddings = [base_emb] # Start with Level 0 (base embedding)
        for op in self.transformation_ops:
            rolled_embeddings.append(op(base_emb))
        
        # Stack for mixing: (n_levels, B, T, n_embed)
        stacked_embeddings = torch.stack(rolled_embeddings, dim=0)

        # 4. Create Final Dynamic Embedding by soft-mixing
        # Reshape weights for broadcasting: (n_levels, B, T, 1)
        weights = abstraction_weights.permute(2, 0, 1).unsqueeze(-1)
        
        # Weighted sum over the n_levels dimension
        v_final = (stacked_embeddings * weights).sum(dim=0) # (B, T, n_embed)
        # --- RES: Core Logic Ends ---

        # 5. Apply Positional Embeddings to the dynamic embedding
        x = v_final + self.rope(v_final)

        # 6. Process through the transformer blocks
        for block in self.blocks:
            if self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)

        # 7. Calculate loss if targets are provided
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=20):
        # This generate function is taken from your code to ensure compatibility with chunking
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
            seq_len = idx_cond.shape[1]
            pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
            if pad_len != 0:
                padding = torch.zeros((idx_cond.shape[0], pad_len), dtype=torch.long, device=device)
                idx_cond = torch.cat([idx_cond, padding], dim=1)
            
            logits, _ = self(idx_cond)

            logits = logits[:, seq_len - 1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            yield idx_next

# --- 3. Training and Inference Functions ---
def train():
    print(f"--- Starting Training (RES + Chunked Hierarchical Version) ---")
    ### RES ### - Instantiate the new model
    model = RES_CardPassingModel().to(device)
    model.train()
    print(f"Device: {device}, Context: {block_size}, Chunk Size: {chunk_size}, Heads: {n_head}, Params: ~{sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler()

    num_iterations = (len(data) // (block_size * batch_size)) * max_epochs
    print(f"Training for {num_iterations} effective iterations...")

    for iter_num in range(num_iterations):
        xb, yb = get_batch()

        with torch.amp.autocast(device_type=device):
            logits, loss = model(xb, yb)

        if torch.isnan(loss):
            print(f"Loss became NaN at iteration {iter_num+1}. Halting.")
            break

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if (iter_num + 1) % eval_interval == 0:
            print(f"\nIteration {iter_num+1}/{num_iterations} | Loss: {loss.item():.4f}")
            model.eval()
            context = torch.zeros((1, 1), dtype=torch.long, device=device)
            for token_tensor in model.generate(idx=context, max_new_tokens=100):
                char = decode(token_tensor[0].tolist())
                print(char, end='', flush=True)
            model.train()
            print("\n-------------------------")
    
    if 'loss' in locals() and not torch.isnan(loss):
        print(f"Training complete. Saving checkpoint to {CHECKPOINT_PATH}")
        torch.save(model.state_dict(), CHECKPOINT_PATH)

def chat():
    print(f"Checkpoint found at '{CHECKPOINT_PATH}'. Entering chat mode.")
    print("Type 'exit' or 'quit' to end the session.")
    
    ### RES ### - Instantiate the new model
    model = RES_CardPassingModel().to(device)
    print("Loading model...")
    try:
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        model.eval()
        print(f"Model loaded successfully. Params: ~{sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    except Exception as e:
        print(f"Error loading model checkpoint: {e}")
        return

    while True:
        prompt = input("\n> ")
        if prompt.lower() in ['exit', 'quit']: break
        if not prompt: continue

        context = torch.tensor(encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
        
        print(prompt, end='', flush=True)
        
        try:
            for token_tensor in model.generate(idx=context, max_new_tokens=500, temperature=0.8, top_k=50):
                char = decode(token_tensor[0].tolist())
                print(char, end='', flush=True)
        except KeyboardInterrupt:
            print("\nGeneration interrupted.")
            continue
        except Exception as e:
            print(f"\nAn error occurred during generation: {e}")
            continue
            
    print("\nExiting chat mode.")

# --- 4. Main Execution Logic ---
if __name__ == '__main__':
    print(f"Using device: {device}")
    if os.path.exists(CHECKPOINT_PATH):
        chat()
    else:
        print(f"Checkpoint '{CHECKPOINT_PATH}' not found. Starting training...")
        train()