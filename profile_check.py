import pandas as pd, numpy as np
import openpyxl, os

base = r"C:\Users\Lenovo\.gemini\antigravity\scratch\space-weather-solar-analytics"
csv_path = os.path.join(base, "data", "raw", "RAW_Satellite_Power_Panel1_Panel2_May2024.csv")
df_csv = pd.read_csv(csv_path)

df_csv['timestamp'] = pd.to_datetime(df_csv['timestamp'])
df_csv = df_csv.sort_values('timestamp').reset_index(drop=True)
time_diffs = df_csv['timestamp'].diff().dropna()
duplicates = df_csv.duplicated(subset=['timestamp']).sum()
print(f"CSV row count: {len(df_csv)}")
print(f"Timestamp duplicates: {duplicates}")
print(f"Timestamp gaps (min, max, median): {time_diffs.min()}, {time_diffs.max()}, {time_diffs.median()}")

print("\n--- CSV Column Stats ---")
for col in df_csv.columns:
    if col == 'timestamp': continue
    s = df_csv[col]
    print(f"{col}: min={s.min()}, max={s.max()}, mean={s.mean():.4f}, median={s.median():.4f}, zeros={(s==0).sum()}, negs={(s<0).sum()}, nans={s.isna().sum()}")

print("\n--- Ratios Check ---")
for v_col, p_col in [('v_in_0', 'Panel1_Voltage_V'), ('c_in_0', 'Panel1_Current_A'), ('v_in_1', 'Panel2_Voltage_V'), ('c_in_1', 'Panel2_Current_A')]:
    ratio = df_csv[v_col] / df_csv[p_col].replace(0, np.nan)
    print(f"Ratio {v_col} / {p_col}: unique={ratio.nunique()}, mean={ratio.mean():.6f}, std={ratio.std():.6f}")

# FFT for orbital period on Total_Solar_Power_W
power = df_csv['Total_Solar_Power_W'].values
power_detrend = power - np.mean(power)
fft_vals = np.fft.rfft(power_detrend)
fft_freq = np.fft.rfftfreq(len(power), d=1.0) # assuming 1 step per row, let's check time delta median
dt_minutes = time_diffs.median().total_seconds() / 60.0
fft_freq_min = fft_freq / dt_minutes
peak_idx = np.argmax(np.abs(fft_vals[1:])) + 1
dominant_freq = fft_freq_min[peak_idx]
orbital_period = 1.0 / dominant_freq if dominant_freq > 0 else np.nan
print(f"Median dt: {dt_minutes:.2f} mins")
print(f"Dominant orbital period via FFT: {orbital_period:.2f} minutes")

xlsx_path = os.path.join(base, "data", "raw", "All_spaceweather_5M.xlsx")
df_xlsx = pd.read_excel(xlsx_path, sheet_name=0)
time_col = df_xlsx.columns[0]
df_xlsx[time_col] = pd.to_datetime(df_xlsx[time_col])
df_xlsx = df_xlsx.sort_values(time_col).reset_index(drop=True)
print(f"\nXLSX row count: {len(df_xlsx)}")
print(f"XLSX time min: {df_xlsx[time_col].min()}, max: {df_xlsx[time_col].max()}")

# Check sentinels in XLSX
print("\n--- XLSX Sentinel & Missingness Check ---")
for col in df_xlsx.columns:
    if col == time_col: continue
    s = df_xlsx[col]
    sentinel_neg = (s < 0).sum()
    nans = s.isna().sum()
    print(f"{col}: <0 count={sentinel_neg}, NaN count={nans}, min={s.min()}, max={s.max()}")

# SYM_H check
sym_h_col = [c for c in df_xlsx.columns if 'SYM' in c.upper() or 'H' in c.upper()]
print("SYM-H matching columns:", sym_h_col)
if sym_h_col:
    sh = sym_h_col[0]
    min_sym_h = df_xlsx[sh].min()
    min_row = df_xlsx.loc[df_xlsx[sh].idxmin()]
    print(f"SYM_H min value: {min_sym_h} at timestamp {min_row[time_col]}")
