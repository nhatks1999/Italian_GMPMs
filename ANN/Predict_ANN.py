import numpy as np
import pandas as pd
from tensorflow import keras

# Selecting IM: AI, CAV, T90, ASI, SI, PGA_PGV_ratio, EPA_EPV_ratio
IM = "EPA_EPV_ratio"

feature_cols = ["Mw", "HD (km)", "FM_NF", "FM_TF", "FM_SS", "RJB (km)", "Vs30 (m/s)"]
num_cols = ["Mw", "HD (km)", "RJB (km)", "Vs30 (m/s)"]
num_idx = [feature_cols.index(c) for c in num_cols]

df = pd.read_excel("New_data.xlsx")
X = df[feature_cols].to_numpy(dtype=np.float32)

ln_folds = []
for k in range(1, 6):
    scaler = pd.read_csv(f"Model_{IM}/scaler_fold_{k}.csv", index_col="Stat")
    Xs = X.copy()
    Xs[:, num_idx] = (X[:, num_idx] - scaler.loc["mean", num_cols].to_numpy()) / scaler.loc["scale", num_cols].to_numpy()
    model = keras.models.load_model(f"Model_{IM}/model_fold_{k}.keras", compile=False)
    ln_folds.append(model.predict(Xs, verbose=0).ravel().astype(np.float32))
ln_pred = np.mean(ln_folds, axis=0).astype(np.float64)

with pd.ExcelWriter(f"Prediction_{IM}.xlsx") as writer:
    df.assign(**{f"lnY_pred_{IM}": ln_pred}).to_excel(writer, sheet_name="LN_Y", index=False)
    df.assign(**{f"Y_pred_{IM}": np.exp(ln_pred)}).to_excel(writer, sheet_name="Y_LINEAR", index=False)