"""Cover & Thomas Ch 13-17 Lab: Perplexity, VAE ELBO & RLHF Gibbs Optimal Policy."""
import math
import numpy as np


def verify_ch13_17() -> None:
    # Type 1: Perplexity
    probs = np.array([0.5, 0.25, 0.25, 0.5])
    ce_bits = float(-np.mean(np.log2(probs)))
    ppl = 2.0 ** ce_bits
    assert np.isclose(ce_bits, 1.5) and np.isclose(ppl, math.sqrt(8.0))

    # Type 2: VAE ELBO
    mu, var = 1.0, 0.25
    kl_vae = 0.5 * (mu**2 + var - 1.0 - math.log(var))
    elbo = -2.0 - kl_vae
    assert np.isclose(elbo, -2.81815, atol=1e-4)

    # Type 3: RLHF optimal Gibbs policy pi*(y|x)
    pi_ref = np.array([0.5, 0.5])
    r = np.array([0.0, 2.0])
    beta = 1.0
    unnorm = pi_ref * np.exp(r / beta)
    Z = float(np.sum(unnorm))
    pi_star = unnorm / Z
    kl_rlhf = float(np.sum(pi_star * np.log(pi_star / pi_ref)))
    obj_star = float(pi_star @ r - beta * kl_rlhf)
    assert np.isclose(obj_star, beta * math.log(Z))
    print(f"[PASS] Cover Ch 13-17: PPL={ppl:.3f}, ELBO={elbo:.4f}, RLHF obj={obj_star:.4f} == beta*ln(Z)")


if __name__ == "__main__":
    verify_ch13_17()
