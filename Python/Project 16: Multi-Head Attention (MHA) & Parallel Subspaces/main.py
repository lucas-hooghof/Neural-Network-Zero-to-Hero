import numpy as np

B = 500
SEP = 4
T = 7

VOCAB_SIZE = 5
D = 32

abc = np.random.randint(0, 4, size=(B, 3))
sep = np.full((B, 1), SEP, dtype=np.int64)
cba = abc[:, ::-1]

sequences = np.concatenate([abc, sep, cba], axis=1)

inputs = sequences[:, :-1]
targets = sequences[:, 1:].copy()
targets[:, :-3] = -100

W_EMB = np.random.randn(VOCAB_SIZE,D) * 0.1
W_POS = np.random.randn(T,D) * 0.1


