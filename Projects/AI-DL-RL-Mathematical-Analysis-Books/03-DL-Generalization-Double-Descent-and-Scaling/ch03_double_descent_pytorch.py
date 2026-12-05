"""Chapter 03 PyTorch Lab: Observing the Double Descent Peak at P == N."""
import torch

def verify_double_descent():
    torch.manual_seed(42)
    N, D_full = 40, 120
    Z_train = torch.randn(N, D_full)
    Z_test = torch.randn(200, D_full)
    w_true = torch.randn(D_full) / (D_full ** 0.5)
    y_train = Z_train @ w_true + 0.3 * torch.randn(N)
    y_test = Z_test @ w_true

    def test_mse(P):
        X_tr, X_te = Z_train[:, :P], Z_test[:, :P]
        w_hat = torch.linalg.pinv(X_tr) @ y_train
        return ((X_te @ w_hat - y_test) ** 2).mean().item()

    mse_under = test_mse(15)
    mse_peak = test_mse(40)   # P == N interpolation threshold!
    mse_over = test_mse(120)  # P >> N overparameterized descent!
    assert mse_peak > mse_under and mse_peak > mse_over, (mse_under, mse_peak, mse_over)
    print(f"[PASS] Double Descent MSE: P=15 -> {mse_under:.2f}, P=40(peak) -> {mse_peak:.2f}, P=120 -> {mse_over:.2f}")

if __name__ == "__main__":
    verify_double_descent()
