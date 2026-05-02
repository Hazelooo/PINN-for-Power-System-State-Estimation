import os
import random
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor


@dataclass
class RFConfig:
    data_path: str = "data/ieee118_dataset.npz"
    results_path: str = "results/random_forest_results.npz"
    n_estimators: int = 100
    random_state: int = 42
    n_jobs: int = -1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def relative_error(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    denom = np.linalg.norm(y_true)
    if denom < 1e-12:
        return float("nan")
    return float(np.linalg.norm(y_pred - y_true) / denom)


def inverse_standardize(y_std: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return y_std * std + mean


def compute_voltage_metrics(
    y_pred_std: np.ndarray,
    y_true_std: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    n_bus: int,
    split_name: str,
) -> dict:
    """
    Metrics are computed ONLY on voltage magnitude Vm.

    Assumed target layout:
        y = [Vm, theta]
    so the first n_bus dimensions correspond to Vm.
    """
    y_pred = inverse_standardize(y_pred_std, y_mean, y_std)
    y_true = inverse_standardize(y_true_std, y_mean, y_std)

    vm_pred = y_pred[:, :n_bus]
    vm_true = y_true[:, :n_bus]

    # rmse = float(np.sqrt(np.mean((vm_pred - vm_true) ** 2)))
    # mae = float(np.mean(np.abs(vm_pred - vm_true)))
    # rel = relative_error(vm_pred, vm_true)

    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(np.abs(y_pred - y_true)))
    rel = relative_error(y_pred, y_true)

    print(f"\n[{split_name} - Voltage Metrics]")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE : {mae:.6f}")
    print(f"Rel : {rel:.6%}")

    return {
        "rmse": rmse,
        "mae": mae,
        "relative_error": rel,
        "vm_pred": vm_pred,
        "vm_true": vm_true,
        "y_pred": y_pred,
        "y_true": y_true,
    }


def main() -> None:
    cfg = RFConfig()
    set_seed(cfg.random_state)
    os.makedirs(os.path.dirname(cfg.results_path), exist_ok=True)

    # ===== Load dataset =====
    data = np.load(cfg.data_path)

    X_train = data["X_train_std"].astype(np.float32)
    Y_train = data["Y_train_std"].astype(np.float32)

    X_test = data["X_test_std"].astype(np.float32)
    Y_test = data["Y_test_std"].astype(np.float32)

    X_ood = data["X_ood_std"].astype(np.float32)
    Y_ood = data["Y_ood_std"].astype(np.float32)

    y_mean = data["y_mean"].astype(np.float64)
    y_std = data["y_std"].astype(np.float64)

    # IEEE 118-bus
    n_bus = 118

    print("X_train   :", X_train.shape)
    print("Y_train   :", Y_train.shape)
    print("X_test    :", X_test.shape)
    print("X_ood     :", X_ood.shape)

    # ===== Model =====
    model = RandomForestRegressor(
        n_estimators=cfg.n_estimators,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, Y_train)
    print("Model trained.")

    # ===== Prediction =====
    y_pred_test_std = model.predict(X_test)
    y_pred_ood_std = model.predict(X_ood)

    # ===== Metrics on voltage only =====
    test_metrics = compute_voltage_metrics(
        y_pred_std=y_pred_test_std,
        y_true_std=Y_test,
        y_mean=y_mean,
        y_std=y_std,
        n_bus=n_bus,
        split_name="Test (In-Distribution)",
    )

    ood_metrics = compute_voltage_metrics(
        y_pred_std=y_pred_ood_std,
        y_true_std=Y_ood,
        y_mean=y_mean,
        y_std=y_std,
        n_bus=n_bus,
        split_name="OOD (Scaled Load)",
    )

    generalization_gap = ood_metrics["rmse"] - test_metrics["rmse"]
    print(f"\nGeneralization Gap (OOD RMSE - Test RMSE): {generalization_gap:.6f}")

    # ===== Save results =====
    np.savez(
        cfg.results_path,
        y_pred_test_std=y_pred_test_std,
        y_true_test_std=Y_test,
        y_pred_ood_std=y_pred_ood_std,
        y_true_ood_std=Y_ood,
        y_mean=y_mean,
        y_std=y_std,
        test_rmse=test_metrics["rmse"],
        test_mae=test_metrics["mae"],
        test_relative_error=test_metrics["relative_error"],
        ood_rmse=ood_metrics["rmse"],
        ood_mae=ood_metrics["mae"],
        ood_relative_error=ood_metrics["relative_error"],
        generalization_gap=generalization_gap,
    )

    print(f"\nSaved results to: {cfg.results_path}")


if __name__ == "__main__":
    main()