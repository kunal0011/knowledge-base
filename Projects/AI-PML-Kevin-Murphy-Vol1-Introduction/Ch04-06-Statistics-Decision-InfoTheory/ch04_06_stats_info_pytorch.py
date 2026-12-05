"""Chapters 4-6 PyTorch Lab: Beta-Binomial Conjugacy, Decision Risk, and Asymmetric Costs."""
import torch

def verify_beta_binomial():
    alpha0, beta0 = 3.0, 7.0
    clicks, total = 12.0, 40.0
    alpha_post = alpha0 + clicks
    beta_post = beta0 + (total - clicks)
    pred_prob = alpha_post / (alpha_post + beta_post)
    assert abs(pred_prob - 0.30) < 1e-6
    print(f"[PASS] Beta-Binomial posterior Beta({alpha_post:.0f}, {beta_post:.0f}), pred={pred_prob:.3f}")

def verify_decision_risk():
    probs = torch.tensor([0.65, 0.25, 0.10])
    reject_cost = 0.25
    classify_risk = 1.0 - probs.max().item()
    decision = "REJECT" if classify_risk > reject_cost else "CLASSIFY"
    assert decision == "REJECT" and abs(classify_risk - 0.35) < 1e-6
    print(f"[PASS] Decision Theory: classify_risk={classify_risk:.2f} > {reject_cost:.2f} -> {decision}")

if __name__ == "__main__":
    verify_beta_binomial()
    verify_decision_risk()
