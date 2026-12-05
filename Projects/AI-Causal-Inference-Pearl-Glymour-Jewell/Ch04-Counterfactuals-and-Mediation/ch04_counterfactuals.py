"""Pearl Ch 4 Lab: 3-Step Counterfactual Algorithm & Linear Mediation (NDE/NIE)."""
import numpy as np


def main() -> None:
    # Numerical 1: Abduction -> Action -> Prediction
    x_obs, z_obs, y_obs = 1.0, 4.0, 15.0
    # Step 1: Abduction
    u_z = z_obs - 2.0 * x_obs
    u_y = y_obs - x_obs - 3.0 * z_obs
    # Step 2 & 3: Action X := 2, Prediction
    x_cf = 2.0
    z_cf = 2.0 * x_cf + u_z
    y_cf = x_cf + 3.0 * z_cf + u_y
    print(f"Abducted (u_z={u_z}, u_y={u_y}) -> Counterfactual Y_(X=2) = {y_cf}")
    assert np.isclose(u_z, 2.0) and np.isclose(u_y, 2.0) and np.isclose(y_cf, 22.0)

    # Numerical 2: NDE & NIE Monte Carlo check
    rng = np.random.default_rng(1)
    n = 10000
    uz = rng.normal(size=n)
    uy = rng.normal(size=n)
    z0 = 2 * 0 + uz
    z1 = 2 * 1 + uz
    y_0_z0 = 0 + 3 * z0 + uy
    y_1_z0 = 1 + 3 * z0 + uy
    y_0_z1 = 0 + 3 * z1 + uy
    nde = np.mean(y_1_z0 - y_0_z0)
    nie = np.mean(y_0_z1 - y_0_z0)
    print(f"NDE = {nde:.3f} (exact 1), NIE = {nie:.3f} (exact 6), Total = {nde+nie:.3f}")
    assert np.isclose(nde, 1.0) and np.isclose(nie, 6.0)
    print("Ch04 verification passed!")


if __name__ == "__main__":
    main()
