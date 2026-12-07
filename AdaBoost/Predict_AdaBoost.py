import numpy as np
import pandas as pd
import joblib

# Selecting IM: AI, CAV, T90, ASI, SI, PGA_PGV_ratio, EPA_EPV_ratio
IM = "EPA_EPV_ratio"

feature_cols = ["Mw", "HD (km)", "FM_NF", "FM_TF", "FM_SS", "RJB (km)", "Vs30 (m/s)"]

df = pd.read_excel("New_data.xlsx")
X = df[feature_cols].to_numpy(dtype=np.float32)

models = [joblib.load(f"Model_{IM}/model_fold_{k}.joblib") for k in range(1, 6)]
ln_pred = np.mean([m.predict(X).astype(np.float32) for m in models], axis=0).astype(np.float64)

with pd.ExcelWriter(f"Prediction_{IM}.xlsx") as writer:
    df.assign(**{f"lnY_pred_{IM}": ln_pred}).to_excel(writer, sheet_name="LN_Y", index=False)
    df.assign(**{f"Y_pred_{IM}": np.exp(ln_pred)}).to_excel(writer, sheet_name="Y_LINEAR", index=False)
