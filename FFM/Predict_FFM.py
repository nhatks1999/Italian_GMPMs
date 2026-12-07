import numpy as np
import pandas as pd

# Selecting IM: AI, CAV, T90, ASI, SI, PGA_PGV_ratio, EPA_EPV_ratio
IM = "EPA_EPV_ratio"

df = pd.read_excel("New_data.xlsx")
coef = pd.read_excel("Coefficients_FFM.xlsx")
a = coef[f"Value_{IM}"].to_numpy(dtype=float)

Mw = df["Mw"].to_numpy(dtype=float)
RJB = df["RJB (km)"].to_numpy(dtype=float)
Vs30 = df["Vs30 (m/s)"].to_numpy(dtype=float)
FN = df["FM_NF"].to_numpy(dtype=float)
FR = df["FM_TF"].to_numpy(dtype=float)

ln_pred = (
    a[0] + a[1] * (Mw - 6.5) + a[2] * (8.5 - Mw) ** 2
    + (a[3] + a[4] * (Mw - 6.5)) * np.log(np.sqrt(RJB ** 2 + a[5] ** 2))
    + a[6] * FN + a[7] * FR
    + a[8] * np.log(np.minimum(Vs30, 1000.0) / 750.0)
)

with pd.ExcelWriter(f"Prediction_{IM}.xlsx") as writer:
    df.assign(**{f"lnY_pred_{IM}": ln_pred}).to_excel(writer, sheet_name="LN_Y", index=False)
    df.assign(**{f"Y_pred_{IM}": np.exp(ln_pred)}).to_excel(writer, sheet_name="Y_LINEAR", index=False)