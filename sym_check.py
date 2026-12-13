import pandas as pd
import os
base = r"C:\Users\Lenovo\.gemini\antigravity\scratch\space-weather-solar-analytics"
df_xlsx = pd.read_excel(os.path.join(base, "data", "raw", "All_spaceweather_5M.xlsx"), sheet_name=0)
time_col = df_xlsx.columns[0]
df_xlsx[time_col] = pd.to_datetime(df_xlsx[time_col])
idx_min = df_xlsx["SYM_H"].idxmin()
print("SYM_H min row:\n", df_xlsx.loc[idx_min, [time_col, "SYM_H"]])
