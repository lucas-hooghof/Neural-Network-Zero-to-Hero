import numpy as np


class Adam:
    def __init__(self, beta1=0.9, beta2=0.999, eps=1e-8):
        self.v = 0
        self.m = 0
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

    def update(self, g):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * g
        self.v = self.beta2 * self.v + (1 - self.beta2) * (g * g)

        mhat = self.m / (1 - self.beta1**self.t)
        vhat = self.v / (1 - self.beta2**self.t)

        return mhat / (np.sqrt(vhat) + self.eps)


def create_spiral_data(samples_per_class=100, classes=3, noise_std=0.2):
    X = np.zeros((samples_per_class * classes, 2))
    y = np.zeros(samples_per_class * classes)

    for c in range(classes):
        ix = range(samples_per_class * c, samples_per_class * (c + 1))
        r = np.arange(samples_per_class) / samples_per_class
        theta = (
            4 * r
            + (2 * np.pi * c) / classes
            + np.random.randn(samples_per_class) * noise_std
        )
        X[ix] = np.c_[r * np.sin(theta), r * np.cos(theta)]
        y[ix] = c

    return X, y


def ReLu(Z):
    return np.maximum(0, Z)


def softmax(Z):
    max_z = np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z - max_z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def forward(X_input, Y_target, params):
    W1, B1, W2, B2, W3, B3 = params
    Z1 = (X_input @ W1) + B1
    A1 = ReLu(Z1)

    Z2 = (A1 @ W2) + B2
    A2 = ReLu(Z2)

    Y_pred = softmax((A2 @ W3) + B3)
    loss = -np.mean(np.sum(Y_target * np.log(Y_pred + 1e-8), axis=1))

    return loss, Z1, Z2, Y_pred, A1, A2


def compute_accuracy(Y_pred, Y_true):
    return np.mean(np.argmax(Y_pred, axis=1) == np.argmax(Y_true, axis=1))


def train(X, Y, optimizer_type="adam", lr=0.01, epochs=500, seed=42):
    np.random.seed(seed)
    # He initialization so gradients flow cleanly in 500 epochs
    W1 = np.random.randn(2, 64) * np.sqrt(2.0 / 2)
    W2 = np.random.randn(64, 64) * np.sqrt(2.0 / 64)
    W3 = np.random.randn(64, 3) * np.sqrt(2.0 / 64)

    B1 = np.zeros((1, 64))
    B2 = np.zeros((1, 64))
    B3 = np.zeros((1, 3))

    params = [W1, B1, W2, B2, W3, B3]
    adam_states = [Adam() for _ in params]
    N = len(X)

    for epoch in range(epochs):
        loss, Z1, Z2, Y_pred, A1, A2 = forward(X, Y, params)

        # Cross-entropy + Softmax gradient averaged over batch
        dY = (Y_pred - Y) / N
        dW3 = A2.T @ dY
        dB3 = np.sum(dY, axis=0, keepdims=True)

        dZ2 = (dY @ W3.T) * (Z2 > 0)
        dW2 = A1.T @ dZ2
        dB2 = np.sum(dZ2, axis=0, keepdims=True)

        dZ1 = (dZ2 @ W2.T) * (Z1 > 0)
        dW1 = X.T @ dZ1
        dB1 = np.sum(dZ1, axis=0, keepdims=True)

        grads = [dW1, dB1, dW2, dB2, dW3, dB3]

        for idx in range(len(params)):
            if optimizer_type == "adam":
                step = adam_states[idx].update(grads[idx])
            else:
                step = grads[idx]
            params[idx] -= lr * step

    final_loss, _, _, Y_pred, _, _ = forward(X, Y, params)
    train_acc = compute_accuracy(Y_pred, Y)
    return params, final_loss, train_acc


# --- Data Setup ---
C = 3
np.random.seed(42)
X, y = create_spiral_data(samples_per_class=100, classes=C, noise_std=0.2)
Y = np.eye(C)[y.ravel().astype(int)]

indices = np.random.permutation(len(X))
X, Y = X[indices], Y[indices]

# --- Run Comparison (500 epochs, lr = 0.01) ---
lr = 0.01
epochs = 500

adam_params, adam_loss, adam_train_acc = train(
    X, Y, optimizer_type="adam", lr=lr, epochs=epochs
)
sgd_params, sgd_loss, sgd_train_acc = train(
    X, Y, optimizer_type="sgd", lr=lr, epochs=epochs
)

print(f"--- Training Results ({epochs} epochs, lr={lr}) ---")
print(f"Adam -> Loss: {adam_loss:.4f} | Train Accuracy: {adam_train_acc * 100:.2f}%")
print(f"SGD  -> Loss: {sgd_loss:.4f} | Train Accuracy: {sgd_train_acc * 100:.2f}%")

assert adam_train_acc > 0.95, f"Expected Adam > 95%, got {adam_train_acc * 100:.2f}%"
assert adam_train_acc > sgd_train_acc + 0.30, "Adam did not significantly outperform SGD"
print("\nVerification Passed: Adam reached >95% training accuracy and outperformed SGD.")

# --- Testing ---
np.random.seed(99)
X_test, y_test = create_spiral_data(samples_per_class=50, classes=C, noise_std=0.2)
Y_test = np.eye(C)[y_test.ravel().astype(int)]

test_loss, _, _, Y_pred_test, _, _ = forward(X_test, Y_test, adam_params)
test_acc = compute_accuracy(Y_pred_test, Y_test)

print("\n--- Adam Test Results ---")
print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")