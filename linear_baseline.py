import os
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error


def relative_error(y_pred, y_true):
    denom = np.linalg.norm(y_true)
    if denom < 1e-12:
        return float("nan")
    return np.linalg.norm(y_pred - y_true) / denom


def inverse_standardize(y_std, y_mean, y_std_scale):
    return y_std * y_std_scale + y_mean


def evaluate_voltage_only(model, X, Y_true_std, n_bus, y_mean, y_std, name=""):
    """
    Evaluate metrics on physical voltage magnitude (p.u.),
    but return standardized predictions for downstream analysis.
    """
    Y_pred_std = model.predict(X)

    # De-standardize ONLY for metric computation
    Y_pred = inverse_standardize(Y_pred_std, y_mean, y_std)
    Y_true = inverse_standardize(Y_true_std, y_mean, y_std)

    V_true = Y_true[:, :n_bus]
    V_pred = Y_pred[:, :n_bus]

    # rmse = np.sqrt(mean_squared_error(V_true, V_pred))
    # mae = mean_absolute_error(V_true, V_pred)
    # rel_err = relative_error(V_pred, V_true)

    rmse = np.sqrt(mean_squared_error(Y_true, Y_pred))
    mae = mean_absolute_error(Y_true, Y_pred)
    rel_err = relative_error(Y_pred, Y_true)

    print(f"\n[{name} - Voltage Only]")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE : {mae:.6f}")
    print(f"Rel : {rel_err:.6%}")

    return {
        "y_pred_std": Y_pred_std,
        "rmse": rmse,
        "mae": mae,
        "relative_error": rel_err,
    }


def main():
    # ===== Load dataset =====
    data = np.load("data/ieee118_dataset.npz")

    # If your new dataset is bus-level Y=[Vm, theta], you can infer this as:
    # n_bus = data["Y_train_std"].shape[1] // 2
    n_bus = 118

    # Use standardized data for training
    X_train = data["X_train_std"]
    Y_train = data["Y_train_std"]

    X_test = data["X_test_std"]
    Y_test = data["Y_test_std"]

    X_ood = data["X_ood_std"]
    Y_ood = data["Y_ood_std"]

    y_mean = data["y_mean"]
    y_std = data["y_std"]

    print("Train shape:", X_train.shape)
    print("Output dim :", Y_train.shape)

    # ===== Train Linear Regression =====
    model = LinearRegression()
    model.fit(X_train, Y_train)

    print("\nModel trained.")

    # ===== Evaluate =====
    test_result = evaluate_voltage_only(
        model, X_test, Y_test, n_bus, y_mean, y_std, "Test (In-Distribution)"
    )
    ood_result = evaluate_voltage_only(
        model, X_ood, Y_ood, n_bus, y_mean, y_std, "OOD (Scaled Load)"
    )

    # ===== Save standardized predictions for later CSR / physics analysis =====
    os.makedirs("results", exist_ok=True)
    np.savez(
        "results/linear_results.npz",
        y_pred_test_std=test_result["y_pred_std"],
        y_true_test_std=Y_test,
        y_pred_ood_std=ood_result["y_pred_std"],
        y_true_ood_std=Y_ood,
        y_mean=y_mean,
        y_std=y_std,
        test_rmse=test_result["rmse"],
        test_mae=test_result["mae"],
        test_relative_error=test_result["relative_error"],
        ood_rmse=ood_result["rmse"],
        ood_mae=ood_result["mae"],
        ood_relative_error=ood_result["relative_error"],
    )

    print("\nSaved standardized predictions to results/linear_results.npz")


if __name__ == "__main__":
    main()