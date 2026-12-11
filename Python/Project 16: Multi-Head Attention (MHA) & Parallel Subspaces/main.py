import numpy as np

B = 500
SEP = 4
T_full = 7
T = T_full - 1  # 6 input tokens

VOCAB_SIZE = 5
DM = 32
H = 4
DK = DM // H  # Fixed to integer division
EPOCH = 5000

learning_rate = 0.1


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def cross_entropy_loss_and_grads(logits, targets):
    B, T_len, V = logits.shape
    logits_flat = logits.reshape(-1, V)
    targets_flat = targets.reshape(-1)

    shifted_logits = logits_flat - np.max(logits_flat, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted_logits)
    probs_flat = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    valid_mask = targets_flat != -100
    num_valid = np.maximum(np.sum(valid_mask), 1)

    correct_probs = probs_flat[np.arange(len(targets_flat)), np.where(valid_mask, targets_flat, 0)]
    loss = -np.sum(np.log(correct_probs + 1e-12) * valid_mask) / num_valid

    d_logits_flat = probs_flat.copy()
    d_logits_flat[np.arange(len(targets_flat)), np.where(valid_mask, targets_flat, 0)] -= 1.0
    d_logits_flat[~valid_mask] = 0.0
    d_logits_flat /= num_valid

    d_logits = d_logits_flat.reshape(B, T_len, V)
    return loss, d_logits

def generate(prompt_seq, weights, max_new_tokens=3, H=4, max_len=10):
    W_EMB, W_POS, W_Q, W_K, W_V, W_O, W_VOCAB = weights
    DM = W_EMB.shape[1]
    DK = DM // H
    
    current_seq = list(prompt_seq)
    
    print(f"Initial Prompt: {current_seq}")
    
    for step in range(max_new_tokens):
        inputs = np.array([current_seq], dtype=np.int64)  # Shape: (1, T_cur)
        B, T_cur = inputs.shape
        
        # 1. Forward pass (supporting variable sequence lengths)
        pos = W_POS[:T_cur, :]  # Slice positional embeddings up to current length
        x = W_EMB[inputs] + pos  # (1, T_cur, DM)
        
        Q_proj = x @ W_Q
        K_proj = x @ W_K
        V_proj = x @ W_V
        
        Q = Q_proj.reshape(B, T_cur, H, DK).transpose(0, 2, 1, 3)
        K = K_proj.reshape(B, T_cur, H, DK).transpose(0, 2, 1, 3)
        V = V_proj.reshape(B, T_cur, H, DK).transpose(0, 2, 1, 3)
        
        S = Q @ K.swapaxes(-1, -2) / np.sqrt(DK)
        M = np.triu(np.ones((T_cur, T_cur)), k=1) * -1e9
        S_MASK = S + M
        
        # Softmax
        e_x = np.exp(S_MASK - np.max(S_MASK, axis=-1, keepdims=True))
        A = e_x / e_x.sum(axis=-1, keepdims=True)
        
        O_heads = A @ V
        O = O_heads.transpose(0, 2, 1, 3).reshape(B, T_cur, DM)
        proj = O @ W_O
        logits = proj @ W_VOCAB  # Shape: (1, T_cur, VOCAB_SIZE)
        
        # 2. Extract the logits for the very last token in the sequence
        next_token_logits = logits[0, -1, :]
        
        # 3. Pick the token with the highest logit
        next_token = int(np.argmax(next_token_logits))
        
        # 4. Append to sequence
        current_seq.append(next_token)
        print(f"Step {step+1}: Generated token -> {next_token}")
        
    return current_seq

# --- Data Generation ---
abc = np.random.randint(0, 4, size=(B, 3))
sep = np.full((B, 1), SEP, dtype=np.int64)
cba = abc[:, ::-1]

sequences = np.concatenate([abc, sep, cba], axis=1)  # Shape: (500, 7)
inputs = sequences[:, :-1]                           # Shape: (500, 6)
targets = sequences[:, 1:].copy()                    # Shape: (500, 6)
targets[:, :-3] = -100                               # Compute loss only on last 3 positions

# --- Weight Initialization ---
W_EMB = np.random.randn(VOCAB_SIZE, DM) * 0.1
W_POS = np.random.randn(T, DM) * 0.1                 # Shape: (6, 32)
W_Q = np.random.randn(DM, DM) * 0.1
W_K = np.random.randn(DM, DM) * 0.1
W_V = np.random.randn(DM, DM) * 0.1
W_O = np.random.randn(DM, DM) * 0.1
W_VOCAB = np.random.randn(DM, VOCAB_SIZE) * 0.1

M = np.triu(np.ones((T, T)), k=1) * -1e9

# --- Training Loop ---
for epoch in range(EPOCH):
    # --- Forward Pass ---
    x = W_EMB[inputs] + W_POS  # (B, T, DM)

    Q_proj = x @ W_Q
    K_proj = x @ W_K
    V_proj = x @ W_V

    # Reshape & Transpose to (B, H, T, DK)
    Q = Q_proj.reshape(B, T, H, DK).transpose(0, 2, 1, 3)
    K = K_proj.reshape(B, T, H, DK).transpose(0, 2, 1, 3)
    V = V_proj.reshape(B, T, H, DK).transpose(0, 2, 1, 3)

    S = Q @ K.swapaxes(-1, -2) / np.sqrt(DK)
    S_MASK = S + M

    A = softmax(S_MASK)
    O_heads = A @ V  # (B, H, T, DK)

    O = O_heads.transpose(0, 2, 1, 3).reshape(B, T, DM)
    proj = O @ W_O
    logits = proj @ W_VOCAB  # (B, T, VOCAB_SIZE)

    loss, d_logits = cross_entropy_loss_and_grads(logits, targets)

    # --- Backward Pass ---
    # 1. W_VOCAB Gradient
    dW_VOCAB = np.einsum('btd,btv->dv', proj, d_logits)
    d_proj = d_logits @ W_VOCAB.swapaxes(-1, -2)

    # 2. W_O & Output Projection Gradients
    dW_O = np.einsum('btd,bte->de', O, d_proj)
    dO = d_proj @ W_O.swapaxes(-1, -2)

    # 3. Attention Backward
    dO_heads = dO.reshape(B, T, H, DK).transpose(0, 2, 1, 3)

    dA = dO_heads @ V.swapaxes(-1, -2)
    dV = A.swapaxes(-1, -2) @ dO_heads

    # Softmax gradient backward
    sum_dA_A = np.sum(dA * A, axis=-1, keepdims=True)
    dS = A * (dA - sum_dA_A)
    dS = dS / np.sqrt(DK)

    dQ = dS @ K
    dK = dS.swapaxes(-1, -2) @ Q

    # Reshape attention grads back to (B, T, DM)
    dQ_proj = dQ.transpose(0, 2, 1, 3).reshape(B, T, DM)
    dK_proj = dK.transpose(0, 2, 1, 3).reshape(B, T, DM)
    dV_proj = dV.transpose(0, 2, 1, 3).reshape(B, T, DM)

    # 4. Q, K, V weight gradients
    dW_Q = np.einsum('btd,btk->dk', x, dQ_proj)
    dW_K = np.einsum('btd,btk->dk', x, dK_proj)
    dW_V = np.einsum('btd,btk->dk', x, dV_proj)

    # 5. Embedding & Positional gradients
    dX = (dQ_proj @ W_Q.T) + (dK_proj @ W_K.T) + (dV_proj @ W_V.T)

    dW_EMB = np.zeros_like(W_EMB)
    for b in range(B):
        for t in range(T):
            token_id = inputs[b, t]
            dW_EMB[token_id] += dX[b, t]

    dW_POS = np.sum(dX, axis=0)

    print(f"Epoch {epoch+1}/{EPOCH}, Loss: {loss:.12f}")

    W_EMB -= learning_rate * dW_EMB
    W_POS -= learning_rate * dW_POS
    W_Q -= learning_rate * dW_Q
    W_K -= learning_rate * dW_K
    W_V -= learning_rate * dW_V
    W_O -= learning_rate * dW_O
    W_VOCAB -= learning_rate * dW_VOCAB

trained_weights = (W_EMB, W_POS, W_Q, W_K, W_V, W_O, W_VOCAB)
prompt = [1, 3, 0, 4]

full_sequence = generate(prompt, trained_weights, max_new_tokens=3)
print(f"\nFinal Generated Sequence: {full_sequence}")
print(f"Generated Ending: {full_sequence[-3:]} (Expected: [0, 3, 1])")