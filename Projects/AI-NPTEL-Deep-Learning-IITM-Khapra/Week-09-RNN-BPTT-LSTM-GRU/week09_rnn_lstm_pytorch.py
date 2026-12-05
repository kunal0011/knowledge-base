#!/usr/bin/env python3
"""Week 09 PyTorch Lab: LSTM & GRU Parameter Counts + Additive Cell State."""
import torch
import torch.nn as nn


def run_tests() -> None:
    lstm = nn.LSTM(16, 32)
    gru = nn.GRU(16, 32)
    assert sum(p.numel() for p in lstm.parameters()) == 6400
    assert sum(p.numel() for p in gru.parameters()) == 4800
    print("DL Week 09 RNN, LSTM & GRU PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
