"""Chapter 9 Lab: Complex Inner Products, Hermitian Eigen-Decomposition & 4-Point FFT."""
import numpy as np


def verify_ch09() -> None:
    # Type 1: Complex inner product
    u = np.array([1.0, 1j, 1.0 - 1j])
    v = np.array([2j, 1.0, 1.0 + 1j])
    assert np.isclose(np.linalg.norm(u), 2.0)
    assert np.isclose(np.vdot(u, v), 3j)
    assert np.isclose(np.vdot(v, u), -3j)

    # Type 2: Hermitian spectral decomposition
    A = np.array([[2.0, 1.0 - 1j], [1.0 + 1j, 3.0]])
    assert np.allclose(A.conj().T, A)
    q1 = np.array([1.0 - 1j, 2.0]) / np.sqrt(6.0)
    q2 = np.array([-1.0 + 1j, 1.0]) / np.sqrt(3.0)
    Q = np.column_stack([q1, q2])
    assert np.allclose(Q.conj().T @ Q, np.eye(2))
    assert np.allclose(Q @ np.diag([4.0, 1.0]) @ Q.conj().T, A)

    # Type 3: 4-point DFT F_4 x (note numpy fft uses exp(-2pi i jk / n), Strang uses exp(+2pi i jk / n))
    F4 = np.array([[1, 1, 1, 1],
                   [1, 1j, -1, -1j],
                   [1, -1, 1, -1],
                   [1, -1j, -1, 1j]], dtype=complex)
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = F4 @ x
    assert np.allclose(y, [10.0, -2.0 - 2j, -2.0, -2.0 + 2j])
    assert np.allclose((F4.conj().T @ y) / 4.0, x)
    print("[PASS] Chapter 9: Complex Inner Products, Hermitian & FFT verified")


if __name__ == "__main__":
    verify_ch09()
