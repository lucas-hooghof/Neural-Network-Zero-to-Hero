import numpy as np

def ReLu(Z):
  return np.maximum(0, Z)


def dReLu(Z):
  return (Z > 0).astype(np.float64)


def mse_loss(Y_pred, Y_true):
  return np.mean((Y_pred - Y_true) ** 2)


def layernorm_forward(x, gamma, beta, eps=1e-5):
  mu = np.mean(x, axis=-1, keepdims=True)
  var = np.var(x, axis=-1, keepdims=True)
  inv_std = 1.0 / np.sqrt(var + eps)
  x_hat = (x - mu) * inv_std
  out = gamma * x_hat + beta
  cache = (x_hat, inv_std, gamma)
  return out, cache


def layernorm_backward(dout, cache):
  x_hat, inv_std, gamma = cache
  D = dout.shape[-1]
  reduce_axes = tuple(range(dout.ndim - 1))

  dgamma = np.sum(dout * x_hat, axis=reduce_axes, keepdims=True)
  dbeta = np.sum(dout, axis=reduce_axes, keepdims=True)

  dx_hat = dout * gamma
  sum_dx_hat = np.sum(dx_hat, axis=-1, keepdims=True)
  sum_dx_hat_x_hat = np.sum(dx_hat * x_hat, axis=-1, keepdims=True)

  dx = (inv_std / D) * (D * dx_hat - sum_dx_hat - x_hat * sum_dx_hat_x_hat)
  return dx, dgamma, dbeta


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


# =====================================================================
# PART 1: Finite-Difference Gradient Verification (X in R^{4 x 6 x 16})
# =====================================================================
np.random.seed(42)
X_test = np.random.randn(4, 6, 16).astype(np.float64)
U_upstream = np.random.randn(4, 6, 16).astype(np.float64)
gamma_test = np.random.randn(1, 1, 16).astype(np.float64)
beta_test = np.random.randn(1, 1, 16).astype(np.float64)

_, test_cache = layernorm_forward(X_test, gamma_test, beta_test)
dx_ana, dgamma_ana, dbeta_ana = layernorm_backward(U_upstream, test_cache)


def get_numerical_grad(param, compute_loss_fn, h=1e-6):
  num_grad = np.zeros_like(param)
  it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
  while not it.finished:
    idx = it.multi_index
    orig = param[idx]

    param[idx] = orig + h
    loss_plus = compute_loss_fn()

    param[idx] = orig - h
    loss_minus = compute_loss_fn()

    param[idx] = orig
    num_grad[idx] = (loss_plus - loss_minus) / (2.0 * h)
    it.iternext()
  return num_grad


def test_loss():
  out, _ = layernorm_forward(X_test, gamma_test, beta_test)
  return np.sum(out * U_upstream)


dx_num = get_numerical_grad(X_test, test_loss)
dgamma_num = get_numerical_grad(gamma_test, test_loss)
dbeta_num = get_numerical_grad(beta_test, test_loss)


def rel_error(a, b):
  return np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-12))


err_dx = rel_error(dx_ana, dx_num)
err_dgamma = rel_error(dgamma_ana, dgamma_num)
err_dbeta = rel_error(dbeta_ana, dbeta_num)

print("--- LayerNorm Finite-Difference Check ---")
print(f"dx Relative Error:     {err_dx:.3e} (Pass: {err_dx < 1e-7})")
print(f"dgamma Relative Error: {err_dgamma:.3e} (Pass: {err_dgamma < 1e-7})")
print(f"dbeta Relative Error:  {err_dbeta:.3e} (Pass: {err_dbeta < 1e-7})\n")


# =====================================================================
# PART 2: 10-Layer Residual MLP on Regression Task
# =====================================================================
N = 64
in_dim = 8
D = 32
out_dim = 1
num_layers = 10
learning_rate = 0.005


X_train = np.random.randn(N, in_dim).astype(np.float64)
y_true = (
    np.sin(X_train[:, 0:1]) + (X_train[:, 1:2] ** 2) - 0.5 * X_train[:, 2:3]
).astype(np.float64)

W_in = np.random.randn(in_dim, D).astype(np.float64) * 0.05
B_in = np.zeros((1, D), dtype=np.float64)

gammas = [np.ones((1, D), dtype=np.float64) for _ in range(num_layers)]
betas = [np.zeros((1, D), dtype=np.float64) for _ in range(num_layers)]
Ws = [
    np.random.randn(D, D).astype(np.float64) * 0.05 for _ in range(num_layers)
]
Bs = [np.zeros((1, D), dtype=np.float64) for _ in range(num_layers)]

W_out = np.random.randn(D, out_dim).astype(np.float64) * 0.05
B_out = np.zeros((1, out_dim), dtype=np.float64)

WInAdam, BInAdam = Adam(), Adam()
GammaAdams = [Adam() for _ in range(num_layers)]
BetaAdams = [Adam() for _ in range(num_layers)]
WAdams = [Adam() for _ in range(num_layers)]
BAdams = [Adam() for _ in range(num_layers)]
WOutAdam, BOutAdam = Adam(), Adam()

print("--- Training 10-Layer Residual MLP ---")
for epoch in range(501):

  h = (X_train @ W_in) + B_in

  ln_caches = []
  ln_outs = []
  relu_outs = []

  for l in range(num_layers):
   
    ln_out, cache = layernorm_forward(h, gammas[l], betas[l])
    relu_out = ReLu(ln_out)
    sublayer_out = (relu_out @ Ws[l]) + Bs[l]

    h = h + sublayer_out

    ln_caches.append(cache)
    ln_outs.append(ln_out)
    relu_outs.append(relu_out)

  y_pred = (h @ W_out) + B_out
  error = mse_loss(y_pred, y_true)

  # 2. Backward Pass
  dY = (2.0 / N) * (y_pred - y_true)

  dW_out = h.T @ dY
  db_out = np.sum(dY, axis=0, keepdims=True)
  dh = dY @ W_out.T

  dgammas = [None] * num_layers
  dbetas = [None] * num_layers
  dWs = [None] * num_layers
  dBs = [None] * num_layers

  for l in reversed(range(num_layers)):
    
    dsub = dh
    dWs[l] = relu_outs[l].T @ dsub
    dBs[l] = np.sum(dsub, axis=0, keepdims=True)

    drelu = dsub @ Ws[l].T
    dln_out = drelu * dReLu(ln_outs[l])

    dx_sublayer, dgammas[l], dbetas[l] = layernorm_backward(
        dln_out, ln_caches[l]
    )

    dh = dh + dx_sublayer

  dW_in = X_train.T @ dh
  db_in = np.sum(dh, axis=0, keepdims=True)

  if epoch % 100 == 0:
    grad_norm_layer1 = np.linalg.norm(dWs[0])
    grad_norm_layer10 = np.linalg.norm(dWs[-1])
    print(
        f"Epoch {epoch:3d} | Loss: {error:.5f} | "
        f"Grad Norm L1: {grad_norm_layer1:.4f} | "
        f"Grad Norm L10: {grad_norm_layer10:.4f}"
    )

  W_in -= learning_rate * WInAdam.update(dW_in)
  B_in -= learning_rate * BInAdam.update(db_in)

  for l in range(num_layers):
    gammas[l] -= learning_rate * GammaAdams[l].update(dgammas[l])
    betas[l] -= learning_rate * BetaAdams[l].update(dbetas[l])
    Ws[l] -= learning_rate * WAdams[l].update(dWs[l])
    Bs[l] -= learning_rate * BAdams[l].update(dBs[l])

  W_out -= learning_rate * WOutAdam.update(dW_out)
  B_out -= learning_rate * BOutAdam.update(db_out)