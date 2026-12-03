import numpy as np
import random

class Adam:
    def __init__(self, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def update(self, param, g):
        if self.m is None:
            self.m = np.zeros_like(param)
            self.v = np.zeros_like(param)
            
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * g
        self.v = self.beta2 * self.v + (1 - self.beta2) * (g * g)

        mhat = self.m / (1 - self.beta1**self.t)
        vhat = self.v / (1 - self.beta2**self.t)

        return param - self.lr * mhat / (np.sqrt(vhat) + self.eps)

def generate_sample():
    first_four_idx = random.randint(0, 3)
    seq = [None] * 6
    seq[first_four_idx] = 4
    seq[5] = 4  
    
    for idx in range(6):
        if seq[idx] is None:
            seq[idx] = random.randint(0, 3)

    target = seq[first_four_idx + 1]
    return seq, target

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)

def cross_entropy_loss_and_grads(logits, targets):
    B = logits.shape[0]
    probs = softmax(logits)
    correct_probs = probs[np.arange(B), targets]
    loss = -np.mean(np.log(correct_probs + 1e-12))

    d_logits = probs.copy()
    d_logits[np.arange(B), targets] -= 1.0
    d_logits /= B  
    return loss, d_logits

# --- Dataset Generation ---
dataset = [generate_sample() for _ in range(500)]

test1 = np.array([[0, 4, 3, 1, 2, 4]])
test2 = np.array([[2, 1, 4, 0, 3, 4]])

sequences = np.array([item[0] for item in dataset])
targets = np.array([item[1] for item in dataset])

B = 500
T = 6
D = 16
vocab_size = 5

# --- Parameters Initialization ---
W_EMB = np.random.randn(vocab_size, D) * 0.1
W_POS = np.random.randn(T, D) * 0.1          # Positional embedding table
W_Q = np.random.randn(D, D) * 0.1
W_K = np.random.randn(D, D) * 0.1
W_V = np.random.randn(D, D) * 0.1

W_F = np.random.randn(D, vocab_size) * 0.1
B_F = np.zeros((1, vocab_size))
M = np.triu(np.ones((T, T)) * -1e9, k=1)

# --- Instantiate Adam Optimizers for each parameter ---
opt_emb = Adam(lr=0.01)
opt_pos = Adam(lr=0.01)
opt_q   = Adam(lr=0.01)
opt_k   = Adam(lr=0.01)
opt_v   = Adam(lr=0.01)
opt_f   = Adam(lr=0.01)
opt_bf  = Adam(lr=0.01)

# --- Training Loop ---
for epoch in range(1500):
   # Forward pass: Token embeddings + Positional embeddings[cite: 1]
   token_embeds = W_EMB[sequences]          # Shape: (500, 6, 16)
   x = token_embeds + W_POS                 # Shape: (500, 6, 16) via broadcasting

   Q = x @ W_Q
   K = x @ W_K
   V = x @ W_V

   S = (Q @ np.swapaxes(K, 2, 1)) / np.sqrt(D)
   S_MASK = S + M 

   A = softmax(S_MASK)
   O = A @ V

   O_last = O[:, -1, :]
   logits = O_last @ W_F + B_F

   loss, d_logits = cross_entropy_loss_and_grads(logits, targets)

   dw_F = np.swapaxes(O_last, 0, 1) @ d_logits
   db_fc = np.sum(d_logits, axis=0, keepdims=True)
   dO_last = d_logits @ np.swapaxes(W_F, 0, 1)

   dO = np.zeros_like(O)                           
   dO[:, -1, :] = dO_last

   dA = dO @ np.swapaxes(V, -1, -2)                
   dV = np.swapaxes(A, -1, -2) @ dO                
   sum_dA_A = np.sum(dA * A, axis=-1, keepdims=True)
   dS = A * (dA - sum_dA_A)                        

   scale = np.sqrt(D)
   dQ = (dS @ K) / scale                           
   dK = (np.swapaxes(dS, -1, -2) @ Q) / scale      
   
   dW_Q = np.einsum('btd,btk->dk', x, dQ)              
   dW_K = np.einsum('btd,btk->dk', x, dK)              
   dW_V = np.einsum('btd,btk->dk', x, dV)            
   
   dX = (dQ @ np.swapaxes(W_Q, -1, -2) + 
         dK @ np.swapaxes(W_K, -1, -2) + 
         dV @ np.swapaxes(W_V, -1, -2))            

   # Embedding gradients flow into both token embeddings and positional embeddings
   dW_emb = np.zeros_like(W_EMB)                   
   for b in range(B):
       for t in range(T):
           token_id = sequences[b, t]
           dW_emb[token_id] += dX[b, t]
        
   dW_pos = np.sum(dX, axis=0)  # Sum positional gradients across the batch dimension[cite: 1]

   # Apply Adam Optimizer Updates
   W_EMB = opt_emb.update(W_EMB, dW_emb)
   W_POS = opt_pos.update(W_POS, dW_pos)
   W_Q   = opt_q.update(W_Q, dW_Q)
   W_K   = opt_k.update(W_K, dW_K)
   W_V   = opt_v.update(W_V, dW_V)
   W_F   = opt_f.update(W_F, dw_F)
   B_F   = opt_bf.update(B_F, db_fc)

   if epoch % 200 == 0:
       print(f"Epoch {epoch} | Loss: {loss:.4f}")

# --- Test Inference Function ---
def predict(test_seq):
    x = W_EMB[test_seq] + W_POS  # Include positional embeddings during inference
    q = x @ W_Q
    k = x @ W_K
    v = x @ W_V
    s = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(D)
    a = softmax(s + M)
    o = a @ v
    logits = o[:, -1, :] @ W_F + B_F
    return np.argmax(logits, axis=-1)[0]

pred1 = predict(test1)
pred2 = predict(test2)

print(f"\nInput:  {test1[0].tolist()}")
print(f"Output prediction at index 5: {pred1} (Expected: 3)")
print(f"Input:  {test2[0].tolist()}")
print(f"Output prediction at index 5: {pred2} (Expected: 0)")