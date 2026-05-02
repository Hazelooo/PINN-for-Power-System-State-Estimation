from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# Config
# ============================================================

@dataclass
class TrainConfig:
    data_path: str = "data/ieee118_dataset.npz"
    results_path: str = "results/pinn_results.npz"

    batch_size: int = 128
    lr: float = 1e-3
    epochs: int = 1000

    hidden_dim: int = 256
    n_hidden_layers: int = 4

    lambda_physics: float = 10
    lambda_warmup_epochs: int = 50
    max_grad_norm: float = 1.0

    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Physics stabilization
    vm_min: float = 0.8
    vm_max: float = 1.2
    angle_min: float = -np.pi
    angle_max: float = np.pi


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Helpers
# ============================================================

def inverse_standardize_torch(x_std: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x_std * std + mean


def inverse_standardize_np(x_std: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return x_std * std + mean


def relative_error(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    denom = np.linalg.norm(y_true)
    if denom < 1e-12:
        return float("nan")
    return float(np.linalg.norm(y_pred - y_true) / denom)


def masked_mse(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    x: [batch, n_bus]
    mask: [n_bus] boolean
    """
    if mask.sum().item() == 0:
        return torch.zeros((), dtype=x.dtype, device=x.device)
    x_sel = x[:, mask]
    return torch.mean(x_sel ** 2)


def aggregate_by_bus(n_bus: int, bus_idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.zeros(n_bus, dtype=np.float32)
    for b, v in zip(bus_idx, values):
        out[int(b)] += float(v)
    return out


# ============================================================
# Power-system metadata for IEEE 118
# ============================================================

def build_case118_physics_data():
    """
    Build Ybus and bus-type-aware specification data.

    Physics constraints:
      - PQ buses: enforce P and Q balance
      - PV buses: enforce P balance and Vm setpoint
      - Slack buses: enforce Vm setpoint and theta reference

    Assumes pandapower case118 bus ordering is 0..117 and matches res_bus/Ybus order.
    """
    net = pn.case118()
    pp.runpp(net, calculate_voltage_angles=True, init="auto")

    n_bus = len(net.bus)
    sn_mva = float(net.sn_mva)

    # Ybus
    Ybus = net._ppc["internal"]["Ybus"].toarray()
    G = np.real(Ybus).astype(np.float32)
    B = np.imag(Ybus).astype(np.float32)

    # Bus categories
    slack_buses = set(net.ext_grid["bus"].astype(int).tolist())
    pv_buses = set(net.gen["bus"].astype(int).tolist()) - slack_buses
    pq_buses = set(range(n_bus)) - slack_buses - pv_buses

    pq_mask = np.array([i in pq_buses for i in range(n_bus)], dtype=bool)
    pv_mask = np.array([i in pv_buses for i in range(n_bus)], dtype=bool)
    slack_mask = np.array([i in slack_buses for i in range(n_bus)], dtype=bool)
    p_spec_mask = pq_mask | pv_mask  # buses where P is specified

    # Generator active power setpoints (MW) for PV buses
    p_gen_set_mw = np.zeros(n_bus, dtype=np.float32)
    if len(net.gen) > 0:
        p_gen_set_mw += aggregate_by_bus(
            n_bus=n_bus,
            bus_idx=net.gen["bus"].to_numpy(dtype=int),
            values=net.gen["p_mw"].to_numpy(dtype=float),
        )

    # Voltage setpoints for PV + slack buses
    vm_set = np.full(n_bus, np.nan, dtype=np.float32)

    if len(net.gen) > 0:
        for _, row in net.gen.iterrows():
            vm_set[int(row["bus"])] = float(row["vm_pu"])

    if len(net.ext_grid) > 0:
        for _, row in net.ext_grid.iterrows():
            vm_set[int(row["bus"])] = float(row["vm_pu"])

    vm_set_mask = ~np.isnan(vm_set)
    vm_set[np.isnan(vm_set)] = 0.0

    # Slack angle reference (radians)
    theta_ref = np.zeros(n_bus, dtype=np.float32)
    theta_ref_mask = np.zeros(n_bus, dtype=bool)

    if len(net.ext_grid) > 0:
        for _, row in net.ext_grid.iterrows():
            bus = int(row["bus"])
            va_deg = float(row["va_degree"]) if "va_degree" in net.ext_grid.columns else 0.0
            theta_ref[bus] = np.deg2rad(va_deg)
            theta_ref_mask[bus] = True

    return {
        "n_bus": n_bus,
        "sn_mva": sn_mva,
        "G": G,
        "B": B,
        "pq_mask": pq_mask,
        "pv_mask": pv_mask,
        "slack_mask": slack_mask,
        "p_spec_mask": p_spec_mask,
        "vm_set": vm_set,
        "vm_set_mask": vm_set_mask,
        "theta_ref": theta_ref,
        "theta_ref_mask": theta_ref_mask,
        "p_gen_set_mw": p_gen_set_mw,
    }


# ============================================================
# Model
# ============================================================

class PINN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256, n_hidden_layers: int = 4):
        super().__init__()

        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(n_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, output_dim)]

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================
# Physics loss
# ============================================================

def compute_physics_terms(
    y_pred_std: torch.Tensor,
    x_std_batch: torch.Tensor,
    x_mean_t: torch.Tensor,
    x_std_t: torch.Tensor,
    y_mean_t: torch.Tensor,
    y_std_t: torch.Tensor,
    G_t: torch.Tensor,
    B_t: torch.Tensor,
    p_spec_mask_t: torch.Tensor,
    pq_mask_t: torch.Tensor,
    vm_set_t: torch.Tensor,
    vm_set_mask_t: torch.Tensor,
    theta_ref_t: torch.Tensor,
    theta_ref_mask_t: torch.Tensor,
    p_gen_set_pu_t: torch.Tensor,
    sn_mva: float,
    cfg: TrainConfig,
):
    """
    X = [P_D, Q_D] at bus level, in standardized form
    Y = [Vm, theta] in standardized form

    Enforced constraints:
      PQ buses    : P mismatch, Q mismatch
      PV buses    : P mismatch, Vm setpoint
      Slack buses : Vm setpoint, theta reference
    """

    # de-standardize
    y_pred = inverse_standardize_torch(y_pred_std, y_mean_t, y_std_t)
    x_phys = inverse_standardize_torch(x_std_batch, x_mean_t, x_std_t)

    n_bus = G_t.shape[0]

    vm = y_pred[:, :n_bus]
    va = y_pred[:, n_bus:2 * n_bus]

    # Stabilize physics branch only
    vm = torch.clamp(vm, cfg.vm_min, cfg.vm_max)
    va = torch.clamp(va, cfg.angle_min, cfg.angle_max)

    # Input demands are in MW / MVar -> convert to pu
    p_d_pu = x_phys[:, :n_bus] / sn_mva
    q_d_pu = x_phys[:, n_bus:2 * n_bus] / sn_mva

    # P specified on PQ/PV buses:
    #   P_spec = P_gen_set - P_load
    p_spec = p_gen_set_pu_t.unsqueeze(0) - p_d_pu

    # Q specified only on PQ buses:
    #   Q_spec = -Q_load
    q_spec = -q_d_pu

    # AC power flow equations
    theta_ij = va.unsqueeze(2) - va.unsqueeze(1)       # [B, n, n]
    vm_prod = vm.unsqueeze(2) * vm.unsqueeze(1)        # [B, n, n]

    G = G_t.unsqueeze(0)                               # [1, n, n]
    B = B_t.unsqueeze(0)                               # [1, n, n]

    p_calc = torch.sum(
        vm_prod * (G * torch.cos(theta_ij) + B * torch.sin(theta_ij)),
        dim=2,
    )                                                  # [B, n]

    q_calc = torch.sum(
        vm_prod * (G * torch.sin(theta_ij) - B * torch.cos(theta_ij)),
        dim=2,
    )                                                  # [B, n]

    # Residuals
    p_mis = p_spec - p_calc
    q_mis = q_spec - q_calc
    vm_mis = vm - vm_set_t.unsqueeze(0)
    theta_mis = va - theta_ref_t.unsqueeze(0)

    # Loss components
    loss_p = masked_mse(p_mis, p_spec_mask_t)
    loss_q = masked_mse(q_mis, pq_mask_t)
    loss_vm = masked_mse(vm_mis, vm_set_mask_t)
    loss_theta = masked_mse(theta_mis, theta_ref_mask_t)

    return {
        "loss_p": loss_p,
        "loss_q": loss_q,
        "loss_vm": loss_vm,
        "loss_theta": loss_theta,
        "loss_total": loss_p + loss_q + loss_vm + loss_theta,
    }


# ============================================================
# Eval
# ============================================================

@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        yb_pred = model(xb)
        preds.append(yb_pred.cpu().numpy())
    return np.concatenate(preds, axis=0)


def compute_voltage_metrics(
    y_pred_std: np.ndarray,
    y_true_std: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    n_bus: int,
    split_name: str,
) -> dict:
    y_pred = inverse_standardize_np(y_pred_std, y_mean, y_std)
    y_true = inverse_standardize_np(y_true_std, y_mean, y_std)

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
    }


@torch.no_grad()
def compute_pq_csr(
    y_pred_std: np.ndarray,
    x_std: np.ndarray,
    x_mean: np.ndarray,
    x_std_stats: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    G: np.ndarray,
    B: np.ndarray,
    p_spec_mask: np.ndarray,
    pq_mask: np.ndarray,
    p_gen_set_mw: np.ndarray,
    sn_mva: float,
    eps: float = 1e-3,
) -> float:
    """
    CSR defined on buses with specified algebraic equations:
      - P mismatch on PQ/PV buses
      - Q mismatch on PQ buses
    """
    y_pred = inverse_standardize_np(y_pred_std, y_mean, y_std)
    x_phys = inverse_standardize_np(x_std, x_mean, x_std_stats)

    n_bus = G.shape[0]
    vm = np.clip(y_pred[:, :n_bus], 0.8, 1.2)
    va = np.clip(y_pred[:, n_bus:2 * n_bus], -np.pi, np.pi)

    p_d_pu = x_phys[:, :n_bus] / sn_mva
    q_d_pu = x_phys[:, n_bus:2 * n_bus] / sn_mva
    p_gen_set_pu = p_gen_set_mw / sn_mva

    p_spec = p_gen_set_pu[None, :] - p_d_pu
    q_spec = -q_d_pu

    theta_ij = va[:, :, None] - va[:, None, :]
    vm_prod = vm[:, :, None] * vm[:, None, :]

    p_calc = np.sum(vm_prod * (G[None, :, :] * np.cos(theta_ij) + B[None, :, :] * np.sin(theta_ij)), axis=2)
    q_calc = np.sum(vm_prod * (G[None, :, :] * np.sin(theta_ij) - B[None, :, :] * np.cos(theta_ij)), axis=2)

    p_ok = np.ones((vm.shape[0], n_bus), dtype=bool)
    q_ok = np.ones((vm.shape[0], n_bus), dtype=bool)

    p_ok[:, p_spec_mask] = np.abs((p_spec - p_calc)[:, p_spec_mask]) <= eps
    q_ok[:, pq_mask] = np.abs((q_spec - q_calc)[:, pq_mask]) <= eps

    feasible = np.all(p_ok & q_ok, axis=1)
    return float(np.mean(feasible))


# ============================================================
# Main
# ============================================================

def main():
    cfg = TrainConfig()
    set_seed(cfg.seed)
    os.makedirs(os.path.dirname(cfg.results_path), exist_ok=True)

    # ----- load dataset -----
    data = np.load(cfg.data_path)

    X_train = data["X_train_std"].astype(np.float32)
    Y_train = data["Y_train_std"].astype(np.float32)
    X_test = data["X_test_std"].astype(np.float32)
    Y_test = data["Y_test_std"].astype(np.float32)
    X_ood = data["X_ood_std"].astype(np.float32)
    Y_ood = data["Y_ood_std"].astype(np.float32)

    x_mean = data["x_mean"].astype(np.float32)
    x_std_stats = data["x_std"].astype(np.float32)
    y_mean = data["y_mean"].astype(np.float32)
    y_std = data["y_std"].astype(np.float32)

    input_dim = X_train.shape[1]
    output_dim = Y_train.shape[1]

    if output_dim % 2 != 0:
        raise ValueError(f"Expected output_dim = 2*n_bus for Y=[Vm,theta], got {output_dim}")
    n_bus = output_dim // 2

    if input_dim != 2 * n_bus:
        raise ValueError(
            f"Expected bus-level X=[P_D,Q_D] with input_dim=2*n_bus, got input_dim={input_dim}, n_bus={n_bus}"
        )

    print("Device    :", cfg.device)
    print("X_train   :", X_train.shape)
    print("Y_train   :", Y_train.shape)
    print("n_bus     :", n_bus)
    print("lambda    :", cfg.lambda_physics)

    # ----- physics data -----
    phys = build_case118_physics_data()

    if phys["n_bus"] != n_bus:
        raise ValueError(f"case118 says n_bus={phys['n_bus']}, but dataset implies n_bus={n_bus}")

    G_np = phys["G"]
    B_np = phys["B"]
    sn_mva = phys["sn_mva"]

    # ----- torch tensors -----
    device = cfg.device

    x_mean_t = torch.tensor(x_mean, dtype=torch.float32, device=device)
    x_std_t = torch.tensor(x_std_stats, dtype=torch.float32, device=device)
    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=device)
    y_std_t = torch.tensor(y_std, dtype=torch.float32, device=device)

    G_t = torch.tensor(G_np, dtype=torch.float32, device=device)
    B_t = torch.tensor(B_np, dtype=torch.float32, device=device)

    p_spec_mask_t = torch.tensor(phys["p_spec_mask"], dtype=torch.bool, device=device)
    pq_mask_t = torch.tensor(phys["pq_mask"], dtype=torch.bool, device=device)
    vm_set_t = torch.tensor(phys["vm_set"], dtype=torch.float32, device=device)
    vm_set_mask_t = torch.tensor(phys["vm_set_mask"], dtype=torch.bool, device=device)
    theta_ref_t = torch.tensor(phys["theta_ref"], dtype=torch.float32, device=device)
    theta_ref_mask_t = torch.tensor(phys["theta_ref_mask"], dtype=torch.bool, device=device)
    p_gen_set_pu_t = torch.tensor(phys["p_gen_set_mw"] / sn_mva, dtype=torch.float32, device=device)

    # ----- dataloaders -----
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(Y_test))
    ood_ds = TensorDataset(torch.from_numpy(X_ood), torch.from_numpy(Y_ood))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=cfg.batch_size, shuffle=False)

    # ----- model -----
    model = PINN(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=cfg.hidden_dim,
        n_hidden_layers=cfg.n_hidden_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    data_criterion = nn.MSELoss()

    # ----- training -----
    for epoch in range(1, cfg.epochs + 1):
        model.train()

        total_data = 0.0
        total_phys = 0.0
        total_p = 0.0
        total_q = 0.0
        total_vm = 0.0
        total_theta = 0.0
        total_loss = 0.0
        total_count = 0

        warmup = min(epoch / cfg.lambda_warmup_epochs, 1.0) if cfg.lambda_warmup_epochs > 0 else 1.0
        lambda_now = cfg.lambda_physics * warmup

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            y_pred = model(xb)

            data_loss = data_criterion(y_pred, yb)

            phys_terms = compute_physics_terms(
                y_pred_std=y_pred,
                x_std_batch=xb,
                x_mean_t=x_mean_t,
                x_std_t=x_std_t,
                y_mean_t=y_mean_t,
                y_std_t=y_std_t,
                G_t=G_t,
                B_t=B_t,
                p_spec_mask_t=p_spec_mask_t,
                pq_mask_t=pq_mask_t,
                vm_set_t=vm_set_t,
                vm_set_mask_t=vm_set_mask_t,
                theta_ref_t=theta_ref_t,
                theta_ref_mask_t=theta_ref_mask_t,
                p_gen_set_pu_t=p_gen_set_pu_t,
                sn_mva=sn_mva,
                cfg=cfg,
            )

            phys_loss = phys_terms["loss_total"]
            loss = data_loss + lambda_now * phys_loss

            loss.backward()
            if cfg.max_grad_norm is not None and cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            bs = xb.size(0)
            total_data += data_loss.item() * bs
            total_phys += phys_loss.item() * bs
            total_p += phys_terms["loss_p"].item() * bs
            total_q += phys_terms["loss_q"].item() * bs
            total_vm += phys_terms["loss_vm"].item() * bs
            total_theta += phys_terms["loss_theta"].item() * bs
            total_loss += loss.item() * bs
            total_count += bs

        avg_data = total_data / max(total_count, 1)
        avg_phys = total_phys / max(total_count, 1)
        avg_p = total_p / max(total_count, 1)
        avg_q = total_q / max(total_count, 1)
        avg_vm = total_vm / max(total_count, 1)
        avg_theta = total_theta / max(total_count, 1)
        avg_total = total_loss / max(total_count, 1)

        if epoch == 1 or epoch % 20 == 0 or epoch == cfg.epochs:
            print(
                f"Epoch {epoch:03d}/{cfg.epochs} | "
                f"lambda={lambda_now:.4f} | "
                f"data={avg_data:.6f} | "
                f"phys={avg_phys:.6f} "
                f"(P={avg_p:.6f}, Q={avg_q:.6f}, Vm={avg_vm:.6f}, Th={avg_theta:.6f}) | "
                f"total={avg_total:.6f}"
            )

    # ----- prediction -----
    y_pred_test_std = predict(model, test_loader, device)
    y_pred_ood_std = predict(model, ood_loader, device)

    # ----- metrics -----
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

    test_csr = compute_pq_csr(
        y_pred_std=y_pred_test_std,
        x_std=X_test,
        x_mean=x_mean,
        x_std_stats=x_std_stats,
        y_mean=y_mean,
        y_std=y_std,
        G=G_np,
        B=B_np,
        p_spec_mask=phys["p_spec_mask"],
        pq_mask=phys["pq_mask"],
        p_gen_set_mw=phys["p_gen_set_mw"],
        sn_mva=sn_mva,
        eps=1e-1,
    )

    ood_csr = compute_pq_csr(
        y_pred_std=y_pred_ood_std,
        x_std=X_ood,
        x_mean=x_mean,
        x_std_stats=x_std_stats,
        y_mean=y_mean,
        y_std=y_std,
        G=G_np,
        B=B_np,
        p_spec_mask=phys["p_spec_mask"],
        pq_mask=phys["pq_mask"],
        p_gen_set_mw=phys["p_gen_set_mw"],
        sn_mva=sn_mva,
        eps=1e-1,
    )

    generalization_gap = ood_metrics["rmse"] - test_metrics["rmse"]

    print(f"\nTest CSR (bus-type-aware): {test_csr:.6%}")
    print(f"OOD  CSR (bus-type-aware): {ood_csr:.6%}")
    print(f"Generalization Gap (OOD RMSE - Test RMSE): {generalization_gap:.6f}")

    # ----- save -----
    np.savez(
        cfg.results_path,
        y_pred_test_std=y_pred_test_std,
        y_true_test_std=Y_test,
        y_pred_ood_std=y_pred_ood_std,
        y_true_ood_std=Y_ood,
        x_mean=x_mean,
        x_std=x_std_stats,
        y_mean=y_mean,
        y_std=y_std,
        test_rmse=test_metrics["rmse"],
        test_mae=test_metrics["mae"],
        test_relative_error=test_metrics["relative_error"],
        test_csr=test_csr,
        ood_rmse=ood_metrics["rmse"],
        ood_mae=ood_metrics["mae"],
        ood_relative_error=ood_metrics["relative_error"],
        ood_csr=ood_csr,
        generalization_gap=generalization_gap,
        lambda_physics=cfg.lambda_physics,
        lambda_warmup_epochs=cfg.lambda_warmup_epochs,
    )

    print(f"\nSaved results to: {cfg.results_path}")


if __name__ == "__main__":
    main()