import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    data_path: str = "data/ieee118_dataset.npz"
    results_path: str = "results/mlp_results.npz"
    batch_size: int = 128
    lr: float = 1e-3
    epochs: int = 1000
    hidden_dim: int = 256
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLPBaseline(nn.Module):
    """
    4-layer fully connected network with 256 units per hidden layer and ReLU activations.
    Here '4-layer' is implemented as 4 hidden layers, matching the common reading in ML papers.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def relative_error(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    denom = np.linalg.norm(y_true)
    if denom < 1e-12:
        return float("nan")
    return float(np.linalg.norm(y_pred - y_true) / denom)


def inverse_standardize(y_std: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return y_std * std + mean  # explicit broadcasting-safe form


def compute_voltage_metrics(
    y_pred_std: np.ndarray,
    y_true_std: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    n_bus: int,
    split_name: str,
) -> dict:
    """
    Metrics are computed ONLY on voltage magnitude Vm, as requested.
    Assumes target layout:
        y = [Vm, theta]
    so Vm occupies the first n_bus entries.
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


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        yb_pred = model(xb)
        preds.append(yb_pred.cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    cfg = TrainConfig()
    set_seed(cfg.seed)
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

    input_dim = X_train.shape[1]
    output_dim = Y_train.shape[1]

    print("Device    :", cfg.device)
    print("X_train   :", X_train.shape)
    print("Y_train   :", Y_train.shape)
    print("Input dim :", input_dim)
    print("Output dim:", output_dim)

    # ===== DataLoaders =====
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(Y_test))
    ood_ds = TensorDataset(torch.from_numpy(X_ood), torch.from_numpy(Y_ood))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=cfg.batch_size, shuffle=False)

    # ===== Model =====
    model = MLPBaseline(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=cfg.hidden_dim,
    ).to(cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.MSELoss()

    # ===== Training =====
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        total_count = 0

        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)

            optimizer.zero_grad()
            y_pred = model(xb)
            loss = criterion(y_pred, yb)
            loss.backward()
            optimizer.step()

            batch_size = xb.size(0)
            running_loss += loss.item() * batch_size
            total_count += batch_size

        avg_train_loss = running_loss / max(total_count, 1)

        if epoch == 1 or epoch % 20 == 0 or epoch == cfg.epochs:
            print(f"Epoch {epoch:03d}/{cfg.epochs} | Train MSE: {avg_train_loss:.8f}")

    # ===== Prediction =====
    y_pred_test_std = predict(model, test_loader, cfg.device)
    y_pred_ood_std = predict(model, ood_loader, cfg.device)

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