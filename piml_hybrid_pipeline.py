import os
import sys
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Ensure output directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

WINDOW_SIZE = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# 1. HELPER: NUMERIC-ONLY COLUMN DETECTOR
# =========================================================
def find_col(df, keywords):
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        low = col.lower()
        if any(k in low for k in keywords):
            return col
    return None

# =========================================================
# 2. 5-PARAMETER DANGEROUS ZONE CLASSIFIER
# =========================================================
def classify_zone(mast, magt, alt, pt, dmi):
    if (magt > 0.0) or (alt > 2.0) or (dmi > 400.0) or (magt > -2.0 and alt > 1.0 and dmi > 300.0):
        return "DANGEROUS ZONE (Critical Thaw)"
    elif (magt > -2.0) or (mast > -1.5) or (alt > 1.0) or (pt > 0.5) or (dmi > 250.0):
        return "WARNING (Degrading Permafrost)"
    else:
        return "SAFE (Stable Permafrost)"


# =========================================================
# 3. KUDRYAVTSEV PHYSICAL EQUILIBRIUM MODEL
# =========================================================
def kudryavtsev_physics(Ta, Aa, Z_sn, W):
    """
    Computes physical MAST (Ts), MAGT (Tps), ALT (Z_alt), and PT from
    Air Temp (Ta), Air Amplitude (Aa), Snow Depth (Z_sn), and Soil Water Content (W).
    """
    # Standard physical constants
    rho_sn = 250.0
    C_sn = 2090.0
    lam_t = 1.2
    lam_f = 1.8
    C_t = 2.5e6
    P = 3.1536e7
    L_w = 3.34e8

    lam_sn = 0.021 + 2.5e-6 * (rho_sn ** 2)
    Cv_sn = rho_sn * C_sn

    # Step 1: Snow insulation -> MAST (Ts) & Surface Amplitude (As)
    exponent = -Z_sn * np.sqrt((np.pi * Cv_sn) / (P * lam_sn))
    dT_sn = (Aa / 2.0) * (1.0 - np.exp(exponent))
    dA_sn = (2.0 / np.pi) * dT_sn

    Ts = Ta + dT_sn
    As = np.maximum(Aa - dA_sn, 0.5)

    # Step 2: Thermal offset -> MAGT (Tps)
    r = np.clip(Ts / As, -0.999, 0.999)
    num = 0.5 * Ts * (lam_f + lam_t) + As * ((lam_t - lam_f) / np.pi) * (
        r * np.arcsin(r) + np.sqrt(1.0 - r ** 2)
    )
    Tps = np.where(num < 0.0, num / lam_f, num / lam_t)

    # Step 3: Active Layer Thickness (ALT)
    Q_ph = L_w * np.clip(W, 0.05, 0.60)
    Tz = np.abs(Tps)
    denom_log = np.maximum((As + Q_ph / (2.0 * C_t)) / np.maximum(Tz + Q_ph / (2.0 * C_t), 1e-6), 1.001)
    Ac = ((As - Tz) / np.log(denom_log)) - (Q_ph / (2.0 * C_t))
    Ac = np.maximum(Ac, 0.1)

    alt_num = 2.0 * np.maximum(As - Tz, 0.1) * np.sqrt((lam_t * P * C_t) / np.pi)
    alt_den = np.maximum(2.0 * Ac * C_t + Q_ph, 1.0)
    ALT = np.clip(alt_num / alt_den, 0.15, 3.50)

    # Step 4: Permafrost Thaw (PT) above 0.50m stable baseline
    PT = np.maximum(ALT - 0.50, 0.0)

    return Ts, Tps, ALT, PT


# =========================================================
# 4. UNIVERSAL INPUT PREPARATION (SENSOR OR HISTORICAL CSV)
# =========================================================
def prepare_universal_inputs(csv_path):
    df = pd.read_csv(csv_path)

    temp_col = find_col(df, ["ta_c", "ta", "temp", "t2m", "air"])
    ec_col   = find_col(df, ["ec", "conduct"])
    tds_col  = find_col(df, ["tds", "dmi", "mineral"])
    turb_col = find_col(df, ["turb", "ntu", "opt"])
    snow_col = find_col(df, ["z_sn", "snow", "snodp"])
    moist_col = find_col(df, ["gwet", "moist", "water_content", "w_"])

    if temp_col is None:
        raise ValueError("No numeric Temperature / Ta_C column found in CSV!")

    temp_vals = df[temp_col].astype(float).values
    ec_vals   = df[ec_col].astype(float).values if ec_col else np.full(len(df), 300.0)
    tds_vals  = df[tds_col].astype(float).values if tds_col else ec_vals * 0.5
    turb_vals = df[turb_col].astype(float).values if turb_col else np.full(len(df), 50.0)

    # Auto-detect Historical (sub-zero) vs Lab Water Sensor (room temp)
    if np.nanmean(temp_vals) <= 5.0:
        print(f"\n[Detected Mode] Historical / Observational Permafrost Data | Rows: {len(df)}")
        Ta = temp_vals
        Aa = np.full(len(df), 18.0)
        Z_sn = df[snow_col].astype(float).values if snow_col else np.full(len(df), 0.35)
        W = df[moist_col].astype(float).values if moist_col else np.full(len(df), 0.30)
    else:
        print(f"\n[Detected Mode] Lab Water Sensor Proxy Data | Rows: {len(df)}")
        t_min, t_max = np.nanmin(temp_vals), np.nanmax(temp_vals)
        t_norm = (temp_vals - t_min) / (t_max - t_min + 1e-6)
        Ta = -9.0 + t_norm * 8.5
        Aa = 18.0 + t_norm * 4.5
        Z_sn = 0.25 + (1.0 - t_norm) * 0.20
        W = np.clip(0.25 + (turb_vals / (np.nanmax(turb_vals) + 1e-6)) * 0.15, 0.20, 0.45)

    # Standardize core columns for downstream use
    df["Sensor_Temp"] = temp_vals
    df["Sensor_EC"]   = ec_vals
    df["Sensor_TDS"]  = tds_vals
    df["Sensor_Turb"] = turb_vals

    return df, Ta, Aa, Z_sn, W


# =========================================================
# 5. PYTORCH 1D CNN & LSTM ARCHITECTURES
# =========================================================
class CNN1DModel(nn.Module):
    def __init__(self, n_features, n_targets):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, n_targets)
        )

    def forward(self, x):
        return self.net(x.permute(0, 2, 1))


class LSTMModel(nn.Module):
    def __init__(self, n_features, n_targets):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(64, n_targets)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def train_torch_model(model, X_tr, y_tr, epochs=80, lr=0.005):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    X_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    y_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        opt.step()
    return model


def predict_torch_model(model, X_arr):
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_arr, dtype=torch.float32, device=DEVICE)
        return model(X_t).cpu().numpy()


# =========================================================
# 6. MAIN HYBRID PIML PIPELINE
# =========================================================
def run_hybrid_pipeline(csv_path):
    df, Ta, Aa, Z_sn, W = prepare_universal_inputs(csv_path)

    # Run Kudryavtsev Physics Model
    phy_mast, phy_magt, phy_alt, phy_pt = kudryavtsev_physics(Ta, Aa, Z_sn, W)
    phy_dmi = df["Sensor_TDS"].values

    # Build 8 input features (4 Sensor + 4 Physics) & 5 Targets
    X_raw = np.column_stack([
        df["Sensor_Temp"].values,
        df["Sensor_EC"].values,
        df["Sensor_TDS"].values,
        df["Sensor_Turb"].values,
        phy_mast, phy_magt, phy_alt, phy_pt
    ])
    y_raw = np.column_stack([phy_mast, phy_magt, phy_alt, phy_pt, phy_dmi])

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X_raw)
    y_scaled = scaler_y.fit_transform(y_raw)

    # Create sliding windows (size = 5)
    X_seq, y_seq = [], []
    for i in range(len(X_scaled) - WINDOW_SIZE):
        X_seq.append(X_scaled[i : i + WINDOW_SIZE])
        y_seq.append(y_scaled[i + WINDOW_SIZE - 1])
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)

    X_tr, X_te, y_tr, y_te = train_test_split(X_seq, y_seq, test_size=0.20, random_state=42)

    # Flatten sequences for XGBoost
    X_tr_flat = X_tr.reshape(len(X_tr), -1)
    X_te_flat = X_te.reshape(len(X_te), -1)
    X_all_flat = X_seq.reshape(len(X_seq), -1)

    # 1. Train XGBoost
    xgb_model = MultiOutputRegressor(
        XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.06, random_state=42)
    )
    xgb_model.fit(X_tr_flat, y_tr)
    p_xgb_tr = xgb_model.predict(X_tr_flat)
    p_xgb_te = xgb_model.predict(X_te_flat)
    p_xgb_all = xgb_model.predict(X_all_flat)

    # 2. Train 1D CNN
    cnn_model = train_torch_model(CNN1DModel(X_seq.shape[2], 5), X_tr, y_tr, epochs=80)
    p_cnn_tr = predict_torch_model(cnn_model, X_tr)
    p_cnn_te = predict_torch_model(cnn_model, X_te)
    p_cnn_all = predict_torch_model(cnn_model, X_seq)

    # 3. Train LSTM
    lstm_model = train_torch_model(LSTMModel(X_seq.shape[2], 5), X_tr, y_tr, epochs=80)
    p_lstm_tr = predict_torch_model(lstm_model, X_tr)
    p_lstm_te = predict_torch_model(lstm_model, X_te)
    p_lstm_all = predict_torch_model(lstm_model, X_seq)

    # 4. Combine via Ridge Meta-Learner
    meta_X_tr = np.hstack([p_xgb_tr, p_cnn_tr, p_lstm_tr])
    meta_X_te = np.hstack([p_xgb_te, p_cnn_te, p_lstm_te])
    meta_X_all = np.hstack([p_xgb_all, p_cnn_all, p_lstm_all])

    meta_model = Ridge(alpha=1.0)
    meta_model.fit(meta_X_tr, y_tr)

    pred_te_scaled = meta_model.predict(meta_X_te)
    pred_all_scaled = meta_model.predict(meta_X_all)

    y_te_real = scaler_y.inverse_transform(y_te)
    pred_te_real = scaler_y.inverse_transform(pred_te_scaled)
    pred_all_real = scaler_y.inverse_transform(pred_all_scaled)

    # Evaluation metrics
    mae = mean_absolute_error(y_te_real, pred_te_real)
    rmse = np.sqrt(mean_squared_error(y_te_real, pred_te_real))
    r2_all = r2_score(y_te_real, pred_te_real)

    names = ["MAST (°C)", "MAGT (°C)", "ALT (m)", "PT (m)", "DMI (ppm)"]
    print("\n========================================================")
    print(" COMBINED HYBRID MODEL (XGBoost + 1D CNN + LSTM) RESULTS")
    print("========================================================")
    print(f"Overall -> MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2_all:.4f}")
    for i, name in enumerate(names):
        print(f"  {name:<12} -> R2: {r2_score(y_te_real[:, i], pred_te_real[:, i]):.4f}")

    # Save Models
    torch.save(cnn_model.state_dict(), "models/hybrid_cnn1d.pt")
    torch.save(lstm_model.state_dict(), "models/hybrid_lstm.pt")
    bundle = {
        "xgb": xgb_model,
        "meta": meta_model,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "window_size": WINDOW_SIZE,
        "n_features": X_seq.shape[2],
        "n_targets": 5,
    }
    joblib.dump(bundle, "models/hybrid_ensemble_bundle.pkl")

    # Build Final Output DataFrame (preserving Region, Lat, Lon, Year if present)
    aligned_df = df.iloc[WINDOW_SIZE - 1 : -1].reset_index(drop=True)
    out_df = pd.DataFrame({
        "Pred_MAST_C": np.round(pred_all_real[:, 0], 4),
        "Pred_MAGT_C": np.round(pred_all_real[:, 1], 4),
        "Pred_ALT_m":  np.round(np.maximum(pred_all_real[:, 2], 0.1), 4),
        "Pred_PT_m":   np.round(np.maximum(pred_all_real[:, 3], 0.0), 4),
        "Pred_DMI_ppm": np.round(np.maximum(pred_all_real[:, 4], 0.0), 2),
    })

    # Attach Region & Coordinates (or default to Ladakh if raw sensor CSV)
    out_df["Region"]    = aligned_df["Region"].values if "Region" in aligned_df.columns else "Ladakh (Leh)"
    out_df["Latitude"]  = aligned_df["Latitude"].values if "Latitude" in aligned_df.columns else 34.1526
    out_df["Longitude"] = aligned_df["Longitude"].values if "Longitude" in aligned_df.columns else 77.5771
    if "Year" in aligned_df.columns:
        out_df["Year"] = aligned_df["Year"].values
    if "GEMS Station Number" in aligned_df.columns:
        out_df["Station"] = aligned_df["GEMS Station Number"].values

    # Apply 5-Parameter Dangerous Zone Classification
    out_df["Permafrost_Status"] = [
        classify_zone(r.Pred_MAST_C, r.Pred_MAGT_C, r.Pred_ALT_m, r.Pred_PT_m, r.Pred_DMI_ppm)
        for r in out_df.itertuples()
    ]

    out_path = "data/hybrid_predictions_output.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved hybrid models in 'models/' and predictions in '{out_path}'!")
    print("\nZone Summary:")
    print(out_df["Permafrost_Status"].value_counts().to_string())
    return out_df


# =========================================================
# 7. LIVE SINGLE-READING INFERENCE (FOR ESP32 / FASTAPI)
# =========================================================
def predict_single_live(temp_c, ec, tds, turb):
    bundle = joblib.load("models/hybrid_ensemble_bundle.pkl")
    scaler_X = bundle["scaler_X"]
    scaler_y = bundle["scaler_y"]

    # Map live room-temp sensor to permafrost proxy if > 5°C
    if temp_c > 5.0:
        t_norm = np.clip((temp_c - 15.0) / 20.0, 0.0, 1.0)
        Ta = -9.0 + t_norm * 8.5
        Aa = 18.0 + t_norm * 4.5
        Z_sn = 0.25 + (1.0 - t_norm) * 0.20
    else:
        Ta, Aa, Z_sn = temp_c, 18.0, 0.35

    W = np.clip(0.25 + (turb / 150.0) * 0.15, 0.20, 0.45)
    phy_mast, phy_magt, phy_alt, phy_pt = kudryavtsev_physics(Ta, Aa, Z_sn, W)

    row_x = np.array([[temp_c, ec, tds, turb, phy_mast, phy_magt, phy_alt, phy_pt]])
    row_scaled = scaler_X.transform(row_x)
    seq_scaled = np.repeat(row_scaled[np.newaxis, :, :], bundle["window_size"], axis=1)

    p_xgb = bundle["xgb"].predict(seq_scaled.reshape(1, -1))

    cnn = CNN1DModel(bundle["n_features"], bundle["n_targets"]).to(DEVICE)
    cnn.load_state_dict(torch.load("models/hybrid_cnn1d.pt", map_location=DEVICE))
    p_cnn = predict_torch_model(cnn, seq_scaled)

    lstm = LSTMModel(bundle["n_features"], bundle["n_targets"]).to(DEVICE)
    lstm.load_state_dict(torch.load("models/hybrid_lstm.pt", map_location=DEVICE))
    p_lstm = predict_torch_model(lstm, seq_scaled)

    meta_in = np.hstack([p_xgb, p_cnn, p_lstm])
    pred_real = scaler_y.inverse_transform(bundle["meta"].predict(meta_in))[0]

    mast, magt = float(pred_real[0]), float(pred_real[1])
    alt = max(float(pred_real[2]), 0.1)
    pt = max(float(pred_real[3]), 0.0)
    dmi = max(float(pred_real[4]), 0.0)

    return {
        "Pred_MAST_C": round(mast, 4),
        "Pred_MAGT_C": round(magt, 4),
        "Pred_ALT_m": round(alt, 4),
        "Pred_PT_m": round(pt, 4),
        "Pred_DMI_ppm": round(dmi, 2),
        "Region": "Live ESP32 Node (Ladakh)",
        "Latitude": 34.1526,
        "Longitude": 77.5771,
        "Permafrost_Status": classify_zone(mast, magt, alt, pt, dmi),
    }


if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "data/himalayan_historical_merged.csv"
    run_hybrid_pipeline(csv_file)