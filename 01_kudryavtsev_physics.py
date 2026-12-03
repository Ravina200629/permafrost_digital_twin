import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)

# 1. Load raw sensor data
df = pd.read_csv("water_quality_combined_readings.csv")

def scale_to_range(series, new_min, new_max):
    s_min, s_max = series.min(), series.max()
    if s_max == s_min:
        return np.full(len(series), (new_min + new_max) / 2.0)
    return new_min + (series - s_min) * (new_max - new_min) / (s_max - s_min)

# 2. Proxy mapping for Kudryavtsev physics model
Ta = scale_to_range(df["Temperature_C"], -10.0, -1.0)
Aa = scale_to_range(df["Temperature_C"], 16.0, 22.0)
W = scale_to_range(df["EC_uS_cm"], 0.25, 0.45)
Z_sn = scale_to_range(df["Turbidity_NTU"], 0.15, 0.55)

# 3. Kudryavtsev Equilibrium Model
def kudryavtsev_model(
    Ta, Aa, Z_sn, W,
    rho_sn=250.0, C_sn=2090.0,
    lambda_t=1.2, lambda_f=1.8,
    C_t=2.5e6, C_f=1.9e6,
    P=365 * 86400.0
):
    lambda_sn = 0.021 + 2.5e-6 * (rho_sn ** 2)
    C_v_sn = rho_sn * C_sn
    snow_exp = np.exp(-Z_sn * np.sqrt((np.pi * C_v_sn) / (P * lambda_sn)))
    delta_T_sn = Aa * (1.0 - snow_exp) / 2.0
    delta_A_sn = (2.0 / np.pi) * delta_T_sn

    # MAST (Ts) & Surface Amplitude (As)
    Ts = Ta + delta_T_sn
    As = np.maximum(Aa - delta_A_sn, 0.1)

    # MAGT (T_ps)
    ratio = np.clip(Ts / As, -1.0, 1.0)
    num = (
        0.5 * Ts * (lambda_f + lambda_t)
        + As * ((lambda_t - lambda_f) / np.pi)
        * (ratio * np.arcsin(ratio) + np.sqrt(1.0 - ratio ** 2))
    )
    lambda_star = np.where(num < 0, lambda_f, lambda_t)
    T_ps = num / lambda_star

    # ALT (Z_alt)
    Q_ph = 3.34e8 * W
    T_z = np.abs(T_ps)
    C_act = np.where(T_ps < 0, C_t, C_f)
    lam_act = np.where(T_ps < 0, lambda_t, lambda_f)

    A_c = (As - T_z) / (
        np.log((As + Q_ph / (2.0 * C_act)) / (T_z + Q_ph / (2.0 * C_act))) + 1e-9
    ) - (Q_ph / (2.0 * C_act))
    A_c = np.maximum(A_c, 0.0)

    Z_alt = (
        2.0 * (As - T_z) * np.sqrt((lam_act * P * C_act) / np.pi)
    ) / (2.0 * A_c * C_act + Q_ph)
    Z_alt = np.where(T_ps < 0, Z_alt, 0.0)

    return Ts, T_ps, Z_alt

# 4. Compute Physics Model Outputs
phy_mast, phy_magt, phy_alt = kudryavtsev_model(Ta, Aa, Z_sn, W)

df["Phy_MAST_C"] = phy_mast
df["Phy_MAGT_C"] = phy_magt
df["Phy_ALT_m"] = phy_alt
df["Phy_PT_m"] = np.maximum(phy_alt - 0.50, 0.0)  # Excess thaw above 0.50m baseline
df["DMI_ppm"] = 0.5 * df["EC_uS_cm"]              # Dissolved Minerals & Ions

# Save combined dataset (Sensors + Physics Outputs)
df.to_csv("data/physics_informed_dataset.csv", index=False)
print("Saved data/physics_informed_dataset.csv | Shape:", df.shape)