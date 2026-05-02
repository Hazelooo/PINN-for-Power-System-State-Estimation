from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import pandapower as pp
import pandapower.networks as pn


@dataclass
class StandardizationStats:
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray


def make_case118_net() -> "pp.pandapowerNet":
    return pn.case118()


def safe_std(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    s = x.std(axis=0)
    s[s < eps] = 1.0
    return s


def standardize_train_test(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardizationStats]:
    x_mean = x_train.mean(axis=0)
    x_std = safe_std(x_train)
    y_mean = y_train.mean(axis=0)
    y_std = safe_std(y_train)

    x_train_std = (x_train - x_mean) / x_std
    y_train_std = (y_train - y_mean) / y_std
    x_test_std = (x_test - x_mean) / x_std
    y_test_std = (y_test - y_mean) / y_std

    stats = StandardizationStats(
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )
    return x_train_std, y_train_std, x_test_std, y_test_std, stats


def build_bus_load_vector(net: "pp.pandapowerNet") -> Tuple[np.ndarray, np.ndarray]:
    """
    Aggregate all load elements to bus level.
    Returns:
        p_d_bus: shape [n_bus]
        q_d_bus: shape [n_bus]
    """
    n_bus = len(net.bus)
    p_d_bus = np.zeros(n_bus, dtype=float)
    q_d_bus = np.zeros(n_bus, dtype=float)

    for _, row in net.load.iterrows():
        bus_idx = int(row["bus"])
        p_d_bus[bus_idx] += float(row["p_mw"])
        q_d_bus[bus_idx] += float(row["q_mvar"])

    return p_d_bus, q_d_bus


def extract_input_output(net: "pp.pandapowerNet") -> Tuple[np.ndarray, np.ndarray]:
    """
    Input:
        d = [P_D, Q_D] at bus level
    Output:
        y = [V, theta] at bus level
    """
    p_d_bus, q_d_bus = build_bus_load_vector(net)
    d = np.concatenate([p_d_bus, q_d_bus], axis=0)

    vm = net.res_bus["vm_pu"].to_numpy(dtype=float)
    va_rad = np.deg2rad(net.res_bus["va_degree"].to_numpy(dtype=float))
    y = np.concatenate([vm, va_rad], axis=0)

    return d, y


def perturb_loads(
    net: "pp.pandapowerNet",
    base_p: np.ndarray,
    base_q: np.ndarray,
    sigma: float = 0.1,
    scale: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    clip_min: float = 1e-6,
) -> None:
    """
    Perturb load elements around scaled base case:
        d_i ~ N(scale * base_i, sigma^2 * (scale * base_i)^2)
    """
    if rng is None:
        rng = np.random.default_rng()

    mu_p = scale * base_p
    mu_q = scale * base_q

    std_p = sigma * np.abs(mu_p)
    std_q = sigma * np.abs(mu_q)

    sampled_p = rng.normal(loc=mu_p, scale=std_p)
    sampled_q = rng.normal(loc=mu_q, scale=std_q)

    net.load.loc[:, "p_mw"] = np.maximum(sampled_p, clip_min)
    net.load.loc[:, "q_mvar"] = np.maximum(sampled_q, clip_min)


def solve_power_flow(
    net: "pp.pandapowerNet",
    max_iteration: int = 30,
    tolerance_mva: float = 1e-8,
) -> bool:
    try:
        pp.runpp(
            net,
            algorithm="nr",
            init="auto",
            calculate_voltage_angles=True,
            max_iteration=max_iteration,
            tolerance_mva=tolerance_mva,
            check_connectivity=True,
        )
        return bool(net.converged)
    except Exception:
        return False


def generate_dataset(
    n_samples: int,
    sigma: float = 0.1,
    scale: float = 1.0,
    seed: int = 42,
    verbose_every: int = 200,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    base_net = make_case118_net()
    base_p = base_net.load["p_mw"].to_numpy(dtype=float).copy()
    base_q = base_net.load["q_mvar"].to_numpy(dtype=float).copy()

    X_list = []
    Y_list = []

    attempts = 0
    failures = 0

    while len(X_list) < n_samples:
        attempts += 1
        net = copy.deepcopy(base_net)

        perturb_loads(
            net=net,
            base_p=base_p,
            base_q=base_q,
            sigma=sigma,
            scale=scale,
            rng=rng,
        )

        if not solve_power_flow(net):
            failures += 1
            continue

        d, y = extract_input_output(net)
        X_list.append(d)
        Y_list.append(y)

        if verbose_every and len(X_list) % verbose_every == 0:
            print(
                f"[generate_dataset] kept={len(X_list)}/{n_samples}, "
                f"attempts={attempts}, failed={failures}"
            )

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)

    return {
        "X": X,
        "Y": Y,
        "n_attempts": np.array([attempts], dtype=int),
        "n_kept": np.array([len(X_list)], dtype=int),
        "n_failed": np.array([failures], dtype=int),
    }


def main() -> None:
    train = generate_dataset(
        n_samples=4000,
        sigma=1,
        scale=1.0,
        seed=123,
        verbose_every=500,
    )

    test = generate_dataset(
        n_samples=1000,
        sigma=1,
        scale=1.0,
        seed=456,
        verbose_every=250,
    )

    ood = generate_dataset(
        n_samples=1000,
        sigma=1,
        scale=1.3,
        seed=789,
        verbose_every=250,
    )

    X_train, Y_train = train["X"], train["Y"]
    X_test, Y_test = test["X"], test["Y"]
    X_ood, Y_ood = ood["X"], ood["Y"]

    X_train_std, Y_train_std, X_test_std, Y_test_std, stats = standardize_train_test(
        X_train, Y_train, X_test, Y_test
    )

    X_ood_std = (X_ood - stats.x_mean) / stats.x_std
    Y_ood_std = (Y_ood - stats.y_mean) / stats.y_std

    os.makedirs("data", exist_ok=True)
    np.savez(
        "data/ieee118_dataset.npz",
        X_train=X_train,
        Y_train=Y_train,
        X_test=X_test,
        Y_test=Y_test,
        X_ood=X_ood,
        Y_ood=Y_ood,
        X_train_std=X_train_std,
        Y_train_std=Y_train_std,
        X_test_std=X_test_std,
        Y_test_std=Y_test_std,
        X_ood_std=X_ood_std,
        Y_ood_std=Y_ood_std,
        x_mean=stats.x_mean,
        x_std=stats.x_std,
        y_mean=stats.y_mean,
        y_std=stats.y_std,
    )

    print("Train X shape:", X_train.shape)
    print("Train Y shape:", Y_train.shape)
    print("Test X shape :", X_test.shape)
    print("OOD X shape  :", X_ood.shape)
    print("Failed train samples:", int(train["n_failed"][0]))
    print("Failed test samples :", int(test["n_failed"][0]))
    print("Failed OOD samples  :", int(ood["n_failed"][0]))


if __name__ == "__main__":
    main()