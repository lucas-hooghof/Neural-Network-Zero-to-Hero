import numpy as np

np.random.seed(42)

X = np.random.randn(3, 4)
Y = np.random.randn(3, 2)

W1 = np.random.randn(4, 8)
B1 = np.zeros((1, 8))
W2 = np.random.randn(8, 2)
B2 = np.zeros((1, 2))


def forward_loss(X, Y, W1, B1, W2, B2):
    Z1 = X @ W1 + B1
    A1 = np.maximum(0, Z1)
    Z2 = A1 @ W2 + B2
    loss = np.mean((Z2 - Y) ** 2)
    return loss, (Z1, A1, Z2)


loss, (Z1, A1, Z2) = forward_loss(X, Y, W1, B1, W2, B2)

dZ2 = 2 * (Z2 - Y) / Y.size
dW2 = A1.T @ dZ2
dB2 = np.sum(dZ2, axis=0, keepdims=True)

dZ1 = (dZ2 @ W2.T) * np.where(Z1 > 0, 1, 0)
dW1 = X.T @ dZ1
dB1 = np.sum(dZ1, axis=0, keepdims=True)


def check_gradient(param, grad, name, eps=1e-5):
    num_grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])

    while not it.finished:
        idx = it.multi_index
        orig_val = param[idx]

        param[idx] = orig_val + eps
        loss_plus, _ = forward_loss(X, Y, W1, B1, W2, B2)

        param[idx] = orig_val - eps
        loss_minus, _ = forward_loss(X, Y, W1, B1, W2, B2)

        num_grad[idx] = (loss_plus - loss_minus) / (2 * eps)
        param[idx] = orig_val
        it.iternext()

    rel_error = np.linalg.norm(grad - num_grad) / (
        np.linalg.norm(grad) + np.linalg.norm(num_grad)
    )
    assert rel_error < 1e-7, f"Gradient check failed for {name}: {rel_error}"
    print(f"Relative Error for {name}: {rel_error:.12e}")


params = [
    (W1, dW1, "W1"),
    (B1, dB1, "B1"),
    (W2, dW2, "W2"),
    (B2, dB2, "B2"),
]

for param, grad, name in params:
    check_gradient(param, grad, name)