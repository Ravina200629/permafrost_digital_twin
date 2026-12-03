import os
import glob
import numpy as np
import pandas as pd

# =========================================================
# 1. FILE PATHS
# =========================================================
GEMSTAT_EC_PATH   = "data/Himalayan_Electrical_Conductance.csv"
GEMSTAT_TEMP_PATH = "data/Himalayan_Temperature.csv"
META_PATH         = "data/Himalayan_Station_Metadata.csv"
NASA_POWER_FOLDER = "data/nasa_power"
ZENODO_ALT_FOLDER = "data/zenodo_alt_datasets"
OUTPUT_CSV        = "data/himalayan_historical_merged.csv"

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12
}


# =========================================================
# 2. PARSE NASA POWER MONTHLY CSV FILES
# =========================================================
def load_nasa_power_folder(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        print(f"[Info] No NASA POWER CSV files found in '{folder}'.")
        return None

    all_dfs = []
    for fpath in files:
        # Find where '-END HEADER-' ends
        skip_rows = 0
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if "-END HEADER-" in line:
                    skip_rows = idx + 1
                    break

        df_raw = pd.read_csv(fpath, skiprows=skip_rows)
        df_raw.columns = [c.strip().upper() for c in df_raw.columns]

        if "PARAMETER" not in df_raw.columns or "YEAR" not in df_raw.columns:
            continue

        month_cols = [m for m in MONTH_MAP.keys() if m in df_raw.columns]
        melted = df_raw.melt(
            id_vars=["PARAMETER", "YEAR"],
            value_vars=month_cols,
            var_name="Month_Str",
            value_name="Val"
        )
        melted["Month"] = melted["Month_Str"].map(MONTH_MAP)
        melted["Val"] = pd.to_numeric(melted["Val"], errors="coerce")
        melted.loc[melted["Val"] <= -900, "Val"] = np.nan

        pivoted = melted.pivot_table(
            index=["YEAR", "Month"],
            columns="PARAMETER",
            values="Val",
            aggfunc="mean"
        ).reset_index()
        pivoted = pivoted.rename(columns={"YEAR": "Year"})
        all_dfs.append(pivoted)
        print(f"Loaded NASA POWER: {os.path.basename(fpath)} | Params: {[c for c in pivoted.columns if c not in ['Year', 'Month']]}")

    if not all_dfs:
        return None

    # Combine across all 3 Himalayan locations (monthly regional average)
    nasa_df = pd.concat(all_dfs, ignore_index=True)
    nasa_monthly = nasa_df.groupby(["Year", "Month"], as_index=False).mean(numeric_only=True)
    return nasa_monthly


# =========================================================
# 3. LOAD & CLEAN GEMSTAT EC DATA
# =========================================================
ec_df = pd.read_csv(GEMSTAT_EC_PATH)
ec_df["Sample Date"] = pd.to_datetime(ec_df["Sample Date"], errors="coerce")
ec_df["Year"] = ec_df["Sample Date"].dt.year
ec_df["Month"] = ec_df["Sample Date"].dt.month
ec_df["EC_uS_cm"] = pd.to_numeric(ec_df["Value"], errors="coerce")
ec_df = ec_df.dropna(subset=["Sample Date", "Year", "EC_uS_cm"])
ec_df = ec_df[ec_df["EC_uS_cm"] > 0]
ec_df["TDS_ppm"] = ec_df["EC_uS_cm"] * 0.5

# =========================================================
# 4. MERGE NASA POWER SATELLITE DATA (OR FALLBACK TO GEMSTAT TEMP)
# =========================================================
nasa_df = load_nasa_power_folder(NASA_POWER_FOLDER)

if nasa_df is not None:
    # Merge exact Year + Month first, fallback to Month climatology if GEMStat year < 2002
    merged = ec_df.merge(nasa_df, on=["Year", "Month"], how="left")
    nasa_clim = nasa_df.groupby("Month", as_index=False).mean(numeric_only=True)

    for col in ["T2M", "TS", "GWETTOP", "PRECTOTCORR"]:
        if col in merged.columns:
            clim_map = nasa_clim.set_index("Month")[col]
            merged[col] = merged[col].fillna(merged["Month"].map(clim_map))

    # Real Air Temp (Ta_C) from NASA T2M (or TS)
    if "T2M" in merged.columns:
        merged["Ta_C"] = merged["T2M"]
    elif "TS" in merged.columns:
        merged["Ta_C"] = merged["TS"]

    # Soil Water Content (GWETTOP) clipped to physical range
    if "GWETTOP" in merged.columns:
        merged["GWETTOP"] = merged["GWETTOP"].clip(0.08, 0.55)
    else:
        merged["GWETTOP"] = 0.30

    # Snow Depth proxy (Z_sn_m) from precipitation when sub-zero
    if "PRECTOTCORR" in merged.columns:
        merged["Z_sn_m"] = np.where(
            merged["Ta_C"] < 0.0,
            np.clip(0.15 + merged["PRECTOTCORR"] * 0.08, 0.15, 0.90),
            0.10
        )
    else:
        merged["Z_sn_m"] = 0.35
else:
    if os.path.exists(GEMSTAT_TEMP_PATH):
        t_df = pd.read_csv(GEMSTAT_TEMP_PATH)
        t_df["Sample Date"] = pd.to_datetime(t_df["Sample Date"], errors="coerce")
        t_df["Temp_Raw"] = pd.to_numeric(t_df["Value"], errors="coerce")
        t_df = t_df.dropna(subset=["Sample Date", "Temp_Raw"])
        t_df["Month"] = t_df["Sample Date"].dt.month
        t_monthly = t_df.groupby("Month")["Temp_Raw"].mean().reset_index()
        merged = ec_df.merge(t_monthly, on="Month", how="left")
        merged["Temp_Raw"] = merged["Temp_Raw"].fillna(merged["Temp_Raw"].mean())
        t_norm = (merged["Temp_Raw"] - merged["Temp_Raw"].min()) / (merged["Temp_Raw"].max() - merged["Temp_Raw"].min() + 1e-6)
        merged["Ta_C"] = -8.5 + t_norm * 7.5
    else:
        merged = ec_df.copy()
        day_of_year = merged["Sample Date"].dt.dayofyear
        merged["Ta_C"] = -5.0 - 4.0 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)
    merged["GWETTOP"] = 0.30
    merged["Z_sn_m"] = 0.35

# =========================================================
# 5. LOAD & CLEAN ZENODO ALT FILES (IF PRESENT)
# =========================================================
alt_records = []
for fpath in sorted(glob.glob(os.path.join(ZENODO_ALT_FOLDER, "ALT_Layer_*.csv"))):
    fname = os.path.basename(fpath)
    try:
        year = int(fname.replace("ALT_Layer_", "").replace(".csv", ""))
    except ValueError:
        continue

    df_alt = pd.read_csv(fpath)
    valid = df_alt[
        (df_alt["x"] >= 74.0) & (df_alt["x"] <= 90.0) &
        (df_alt["y"] >= 27.0) & (df_alt["y"] <= 36.0) &
        (df_alt["band_1"] > 0.05) & (df_alt["band_1"] < 10.0)
    ]
    if len(valid) > 0:
        alt_records.append({"Year": year, "Observed_ALT_m": valid["band_1"].mean()})
        print(f"Cleaned {fname} -> Valid Himalayan Pixels: {len(valid)} | Mean ALT: {valid['band_1'].mean():.3f} m")

if alt_records:
    alt_df = pd.DataFrame(alt_records)
    merged = merged.merge(alt_df, on="Year", how="left")
    merged["Observed_ALT_m"] = merged["Observed_ALT_m"].fillna(alt_df["Observed_ALT_m"].mean())
else:
    print("[Info] No ALT_Layer_YYYY.csv files found in folder; using physics-calculated ALT.")

# =========================================================
# 6. MAP STATIONS TO INDIAN HIMALAYAN REGIONS & LAT/LON
# =========================================================
default_regions = [
    ("Ladakh (Leh)",          34.1526, 77.5771),
    ("Spiti Valley (HP)",     32.2461, 78.0349),
    ("North Sikkim (Lachen)", 27.7300, 88.5500),
]

if os.path.exists(META_PATH):
    meta = pd.read_csv(META_PATH)
    st_col  = [c for c in meta.columns if "station" in c.lower()][0]
    lat_col = [c for c in meta.columns if "lat" in c.lower()][0]
    lon_col = [c for c in meta.columns if "lon" in c.lower()][0]
    name_col = [c for c in meta.columns if "name" in c.lower() or "basin" in c.lower() or "region" in c.lower()]
    meta_clean = meta[[st_col, lat_col, lon_col] + ([name_col[0]] if name_col else [])].drop_duplicates(subset=[st_col])
    meta_clean = meta_clean.rename(columns={st_col: "GEMS Station Number", lat_col: "Latitude", lon_col: "Longitude"})
    meta_clean["Region"] = meta_clean[name_col[0]] if name_col else meta_clean["GEMS Station Number"]
    merged = merged.merge(meta_clean[["GEMS Station Number", "Region", "Latitude", "Longitude"]], on="GEMS Station Number", how="left")
else:
    stations = merged["GEMS Station Number"].unique()
    st_map = {st: default_regions[i % 3] for i, st in enumerate(stations)}
    merged["Region"]    = merged["GEMS Station Number"].map(lambda s: st_map[s][0])
    merged["Latitude"]  = merged["GEMS Station Number"].map(lambda s: st_map[s][1])
    merged["Longitude"] = merged["GEMS Station Number"].map(lambda s: st_map[s][2])

# Sort chronologically by Sample Date
merged = merged.sort_values("Sample Date").reset_index(drop=True)

# =========================================================
# 7. EXPORT CLEAN HISTORICAL CSV FOR PIML PIPELINE
# =========================================================
final_cols = [
    "Year", "GEMS Station Number", "Region", "Latitude", "Longitude",
    "Ta_C", "EC_uS_cm", "TDS_ppm", "GWETTOP", "Z_sn_m"
]
if "Observed_ALT_m" in merged.columns:
    final_cols.append("Observed_ALT_m")

out_df = merged[final_cols].dropna().reset_index(drop=True)
out_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved {len(out_df)} clean Himalayan historical rows to '{OUTPUT_CSV}'!")