"""Pearl Ch 1 Lab: Simpson's Paradox & Linear SCM Intervention."""
import numpy as np


def main() -> None:
    # Numerical 1: Simpson's Paradox
    men_drug = 81 / 87
    men_nodrug = 234 / 270
    women_drug = 192 / 263
    women_nodrug = 55 / 80

    comb_drug = (81 + 192) / (87 + 263)
    comb_nodrug = (234 + 55) / (270 + 80)
    assert men_drug > men_nodrug and women_drug > women_nodrug
    assert comb_drug < comb_nodrug  # Paradox!

    p_men = (87 + 270) / 700
    p_women = (263 + 80) / 700
    causal_drug = p_men * men_drug + p_women * women_drug
    causal_nodrug = p_men * men_nodrug + p_women * women_nodrug
    print(f"Combined: drug={comb_drug:.4f} < nodrug={comb_nodrug:.4f}")
    print(f"Causal (stratified): drug={causal_drug:.4f} > nodrug={causal_nodrug:.4f}")
    assert causal_drug > causal_nodrug

    # Numerical 2: Linear SCM
    rng = np.random.default_rng(0)
    n = 50000
    ux = rng.normal(size=n)
    uz = rng.normal(size=n)
    uy = rng.normal(size=n)
    x = ux
    z = 2 * x + uz
    y = 3 * z + uy
    cov_xy = np.cov(x, y)[0, 1]
    y_do_z1 = 3 * 1.0 + uy
    cov_do = np.cov(x, y_do_z1)[0, 1]
    print(f"Cov(X,Y)={cov_xy:.2f} (exact 6), Cov(X,Y|do(Z=1))={cov_do:.3f} (exact 0)")
    assert abs(cov_xy - 6.0) < 0.2 and abs(cov_do) < 0.05
    print("Ch01 verification passed!")


if __name__ == "__main__":
    main()
