import numpy as np

VOCAB_SIZE = 12
T = 4
TOUT = 5
D = 16
H = 4
DH = D // H
B = 64
EPOCH = 500
PLUS = 10
EQUALS = 11

W_EMB = np.random.randn(VOCAB_SIZE,D) * 0.1
W_POS = np.random.randn(T,D) * 0,1

def layernorm_forward(x, gamma, beta, eps=1e-5):
  mu = np.mean(x, axis=-1, keepdims=True)
  var = np.var(x, axis=-1, keepdims=True)
  inv_std = 1.0 / np.sqrt(var + eps)
  x_hat = (x - mu) * inv_std
  out = gamma * x_hat + beta
  cache = (x_hat, inv_std, gamma)
  return out, cache


X_Train = []
Y_Train = []

for i in range(B):
    a,b = np.random.randint(0,9)
    s = (a + b) % 10

    arr = [a,PLUS,b,EQUALS]

    X_Train.append(arr)
    Y_Train.append(s)

for i in range(EPOCH):
    X = W_EMB[X_Train] + W_POS