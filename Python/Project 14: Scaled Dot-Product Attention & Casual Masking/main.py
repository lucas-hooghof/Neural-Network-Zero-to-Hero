import numpy as np

def softmax(x):
  e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
  return e_x / e_x.sum(axis=-1, keepdims=True)

def compute_loss(Q, K, V, M, G_O, D):
    S = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(D)
    S_masked = S + M
    # Softmax
    e_x = np.exp(S_masked - np.max(S_masked, axis=-1, keepdims=True))
    A = e_x / np.sum(e_x, axis=-1, keepdims=True)
    O = A @ V
    return np.sum(O * G_O)

def check_gradient(param_name, param, analytical_grad, Q, K, V, M, G_O, D, eps=1e-5):
    numerical_grad = np.zeros_like(param)
    
    # Iterate through a few random elements (or all, if small) to check
    # Here we check a subset or all elements depending on size
    it = np.nditer(param, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        
        # Perturb positively
        param[idx] += eps
        loss_high = compute_loss(Q, K, V, M, G_O, D)
        
        # Perturb negatively
        param[idx] -= 2 * eps
        loss_low = compute_loss(Q, K, V, M, G_O, D)
        
        # Reset parameter
        param[idx] += eps
        
        # Compute numerical gradient
        numerical_grad[idx] = (loss_high - loss_low) / (2 * eps)
        
        it.iternext()
        
    # Compute Relative Error: ||anal - num|| / (||anal|| + ||num||)
    numerator = np.linalg.norm(analytical_grad - numerical_grad)
    denominator = np.linalg.norm(analytical_grad) + np.linalg.norm(numerical_grad)
    rel_error = numerator / (denominator + 1e-12)
    
    print(f"[{param_name}] Relative Error: {rel_error:.2e}")
    assert rel_error < 1e-7, f"Gradient check failed for {param_name}!"

B = 2   #Batch Size
T = 5   #Amount of tokens
D = 8   #Embedding size

eps = 1e-5

Q = np.random.randn(B,T,D)
K = np.random.randn(B,T,D)
V = np.random.randn(B,T,D)
M = np.triu(np.ones((T,T)) * -1e9,k=1)

S = (Q @ np.swapaxes(K,2,1)) / np.sqrt(D)
S_MASKED = S + M

A = softmax(S_MASKED)
O = (A @ V)

G_O = np.random.randn(B,T,D)
G_V = np.swapaxes(A,2,1) @ G_O
G_A = G_O @ np.swapaxes(V,2,1)
G_S = A * (G_A - np.sum(G_A * A,axis=-1,keepdims=True))
G_Q = G_S @ K / np.sqrt(D)
G_K = np.swapaxes(G_S,2,1) @ Q / np.sqrt(D)

check_gradient("Q",Q,G_Q,Q,K,V,M,G_O,D)
check_gradient("K",K,G_K,Q,K,V,M,G_O,D)
check_gradient("V",V,G_V,Q,K,V,M,G_O,D)

assert np.allclose(np.triu(A,k=1),0.0)