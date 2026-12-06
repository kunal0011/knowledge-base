"""NPTEL DL Week 08 Lab: Depthwise-Separable Conv Savings & ResNet Bottleneck."""
import numpy as np


def main() -> None:
    # Q1: Depthwise-Separable vs Standard Conv
    K, Cin, Cout = 3, 64, 128
    std_params = K * K * Cin * Cout
    ds_params = (K * K * Cin) + (Cin * Cout)
    ratio = std_params / ds_params
    print(f"Standard={std_params}, DepthwiseSep={ds_params}, savings={ratio:.2f}x")
    assert std_params == 73728 and ds_params == 8768

    # ResNet bottleneck (256 -> 64 -> 64 -> 256) vs plain (256 -> 256 -> 256)
    bottleneck = (256 * 64) + (9 * 64 * 64) + (64 * 256)
    plain = 2 * (9 * 256 * 256)
    print(f"ResNet Bottleneck={bottleneck} vs Plain={plain} ({plain/bottleneck:.1f}x smaller)")
    assert bottleneck < plain
    print("Week 08 Modern CNNs verification passed!")


if __name__ == "__main__":
    main()
