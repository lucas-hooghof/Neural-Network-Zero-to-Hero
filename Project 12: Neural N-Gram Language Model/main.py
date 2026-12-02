import numpy as np

# 1. FIX SOFTMAX (Make it row-wise per sample)
def softmax(x):
  e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
  return e_x / e_x.sum(axis=-1, keepdims=True)
def cross_entropy_loss(Y_hat, Y_true, eps=1e-15):
   return -np.sum(Y_true * np.log(Y_hat + eps)) / Y_hat.shape[0]

def ReLu(Z):
   return np.maximum(0,Z)
def dReLu(Z):
   return (Z > 0)

class Adam:
  def __init__(self):
    self.v = 0
    self.m = 0

    self.beta1 = 0.9
    self.beta2 = 0.999
    self.eps = 10**-8

    self.t = 0

  def update(self, g):
    self.t += 1
    self.m = self.beta1 * self.m + (1 - self.beta1) * g
    self.v = self.beta2 * self.v + (1 - self.beta2) * (g * g)

    mhat = self.m / (1 - self.beta1**self.t)
    vhat = self.v / (1 - self.beta2**self.t)

    param = mhat / (np.sqrt(vhat) + self.eps)

    return param



# --- (Keep your helper functions: softmax, cross_entropy_loss, ReLu, dReLu, Adam) ---

text = "hello lucas. hello lucas. hello lancelot. hello lucas. "

C = 3  # Context length
D = 30  # Dimensions
vocab_size = len(set(text))
learning_rate = 0.001

chars = sorted(set(text))
vocab = {char: i for i, char in enumerate(chars)}
reverse_vocab = {i: char for i, char in enumerate(chars)}

# --- Model Weights Initialization ---
embedding = np.random.randn(vocab_size, D) * 0.01
W2 = np.random.randn(C * D, 512) * 0.01
W3 = np.random.randn(512, 512) * 0.01
W4 = np.random.randn(512, 256) * 0.01
W5 = np.random.randn(256, vocab_size) * 0.01

B2 = np.zeros((1, 512))
B3 = np.zeros((1, 512))
B4 = np.zeros((1, 256))
B5 = np.zeros((1, vocab_size))

EmbeddingAdam = Adam()
W2Adam = Adam()
W3Adam = Adam()
W4Adam = Adam()
W5Adam = Adam()
B2Adam = Adam()
B3Adam = Adam()
B4Adam = Adam()
B5Adam = Adam()

# --- Fixed Data Preparation ---
C_list = []
C_true_indices = []

for i, char in enumerate(text):
  if i == 0:
    C_list.append([vocab[" "], vocab[" "], vocab[" "]])
  elif i == 1:
    C_list.append([vocab[" "], vocab[" "], vocab[text[i - 1]]])
  elif i == 2:
    C_list.append([vocab[" "], vocab[text[i - 2]], vocab[text[i - 1]]])
  else:
    C_list.append([vocab[text[i - 3]], vocab[text[i - 2]], vocab[text[i - 1]]])

  # FIXED: Use the character at index i, not the integer counter i
  C_true_indices.append(vocab[char])

N = len(C_list)

# FIXED: Convert integer indices into a One-Hot encoded matrix of shape (N, vocab_size)
y_true = np.zeros((N, vocab_size))
for idx, target_id in enumerate(C_true_indices):
  y_true[idx, target_id] = 1.0

def generate(prompt, num_chars_to_generate=9):
  # 1. Start with the initial prompt text
  generated_text = prompt

  for _ in range(num_chars_to_generate):
    # 2. Get the last C characters to use as the context window
    # If the prompt is shorter than C, pad it with spaces at the beginning
    context_chars = generated_text[-C:]
    if len(context_chars) < C:
      context_chars = " " * (C - len(context_chars)) + context_chars

    # 3. Convert context characters to integer IDs
    context_ids = [vocab[char] for char in context_chars]

    # Shape needs to be (B=1, C) for the forward pass
    inputs = np.array([context_ids], dtype=int)

    # --- FORWARD PASS (Inference Mode) ---
    embed = embedding[inputs]  # Shape: (1, C, D)
    flatten = embed.reshape(1, C * D)  # Shape: (1, C * D)

    Z2 = (flatten @ W2) + B2
    Z3 = (Z2 @ W3) + B3
    A3 = ReLu(Z3)
    Z4 = (A3 @ W4) + B4
    Z5 = (Z4 @ W5) + B5

    y_pred = softmax(Z5)  # Shape: (1, vocab_size)

    # 4. Pick the character with the highest probability (argmax)
    predicted_id = np.argmax(y_pred)
    predicted_char = reverse_vocab[predicted_id]

    # 5. Append the predicted character to our running text
    generated_text += predicted_char

  return generated_text



# --- Training Loop ---
for epoch in range(1000):
  # Forward Pass
 
  embed = embedding[C_list]
  flatten = embed.reshape(N, C * D)

  Z2 = (flatten @ W2) + B2
  Z3 = (Z2 @ W3) + B3
  A3 = ReLu(Z3)
  Z4 = (A3 @ W4) + B4  # Note: your original code had Z3 @ W4, make sure it's A3 if intended!
  Z5 = (Z4 @ W5) + B5

  y_pred = softmax(Z5)

  error = cross_entropy_loss(y_pred, y_true)
  print(f"Epoch {epoch}, Loss: {error:.4f}")

  # Backward Pass
  dY = (
      y_pred - y_true
  ) / N  # Gradient of cross-entropy + softmax combined is (y_pred - y_true)

  dW5 = (Z4.T @ dY)
  db5 = np.sum(dY, axis=0, keepdims=True)
  dZ4 = dY @ W5.T

  dW4 = (A3.T @ dZ4)
  db4 = np.sum(dZ4, axis=0, keepdims=True)
  dZ3 = dZ4 @ W4.T

  dZ3 = dZ3 * dReLu(Z3)

  dW3 = (Z2.T @ dZ3)
  db3 = np.sum(dZ3, axis=0, keepdims=True)
  dZ2 = dZ3 @ W3.T

  dW2 = (flatten.T @ dZ2)
  db2 = np.sum(dZ2, axis=0, keepdims=True)
  d_flatten = dZ2 @ W2.T

  d_embed = d_flatten.reshape(N, C, D)

  dembedding = np.zeros_like(embedding)
  np.add.at(dembedding, C_list, d_embed)

  # Optimizer Updates
  embedding -= learning_rate * EmbeddingAdam.update(dembedding)
  W2 -= learning_rate * W2Adam.update(dW2)
  B2 -= learning_rate * B2Adam.update(db2)
  W3 -= learning_rate * W3Adam.update(dW3)
  B3 -= learning_rate * B3Adam.update(db3)
  W4 -= learning_rate * W4Adam.update(dW4)
  B4 -= learning_rate * B4Adam.update(db4)
  W5 -= learning_rate * W5Adam.update(dW5)
  B5 -= learning_rate * B5Adam.update(db5)

# --- Test it out ---
seed_prompt = "hel"
result = generate(seed_prompt, num_chars_to_generate=9)
print("Generated Output:", result)