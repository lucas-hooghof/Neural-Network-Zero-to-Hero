import numpy as np
import re

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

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


text = "the king rules the kingdom . the queen rules the kingdom . the dog barks loud . the cat meows loud ."

words = re.findall(r"\b\w+\b", text.lower())

word_to_id = {}
for word in words:
    if word not in word_to_id:
        word_to_id[word] = len(word_to_id)

token_ids = [word_to_id[w] for w in words]
vocab_size = len(word_to_id)

window_size = 2
pairs = []
for i, center_id in enumerate(token_ids):
    start = max(0, i - window_size)
    end = min(len(token_ids), i + window_size + 1)
    for j in range(start, end):
        if i != j:
            pairs.append((center_id, token_ids[j]))

embedding_size = 8

np.random.seed(42)
learning_rate = 0.01

W1 = np.random.randn(vocab_size,embedding_size)
W2 = np.random.randn(embedding_size,vocab_size)


for i in range(5000):
   for center_id,context_id in pairs:
      Z1 = W1[center_id]
      Z2 = Z1 @ W2

      y_pred = softmax(Z2)

      error = y_pred.copy()
      error[context_id] -= 1

      dW2 = np.outer(Z1, error) 
      dW1 = np.dot(W2, error)

      W2 = W2 - learning_rate * dW2
      W1[center_id] = W1[center_id] - learning_rate * dW1


print(f"King & Queen: {cosine_similarity(W1[word_to_id["king"]],W1[word_to_id["queen"]])}")
print(f"King & Dog: {cosine_similarity(W1[word_to_id["king"]],W1[word_to_id["dog"]])}")

print(f"Dog & Cat: {cosine_similarity(W1[word_to_id["dog"]],W1[word_to_id["cat"]])}")
print(f"Dog & Kingdom: {cosine_similarity(W1[word_to_id["dog"]],W1[word_to_id["kingdom"]])}")