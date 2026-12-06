"""NPTEL DL Week 09 Lab: LSTM/GRU Parameter Count & Gradient Clipping."""
import numpy as np


def main() -> None:
    d, h = 50, 100
    lstm_p = 4 * h * (h + d + 1)
    gru_p = 3 * h * (h + d + 1)
    assert lstm_p == 60400 and gru_p == 45300

    g = np.array([3.0, 4.0])
    c = 2.0
    norm = np.linalg.norm(g)
    g_clip = g * (c / norm) if norm > c else g
    assert np.allclose(g_clip, [1.2, 1.6]) and np.isclose(np.linalg.norm(g_clip), 2.0)
    print("Week 09 RNN/LSTM verification passed!")


if __name__ == "__main__":
    main()
