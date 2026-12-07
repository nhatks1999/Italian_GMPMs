import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Selecting IM: AI, CAV, T90, ASI, SI, PGA_PGV_ratio, EPA_EPV_ratio
IM = "EPA_EPV_ratio"

feature_cols = ["Mw", "HD (km)", "FM_NF", "FM_TF", "FM_SS", "RJB (km)", "Vs30 (m/s)"]
num_cols = ["Mw", "HD (km)", "RJB (km)", "Vs30 (m/s)"]
num_idx = [feature_cols.index(c) for c in num_cols]


@keras.utils.register_keras_serializable(package="sodnn")
class SecondOrderDense(layers.Layer):
    def __init__(self, units, activation=None, kernel_regularizer=None, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = keras.activations.get(activation)
        self.kernel_regularizer = regularizers.get(kernel_regularizer)

    def build(self, input_shape):
        d = int(input_shape[-1])

        def kernel(name):
            return self.add_weight(name=name, shape=(d, self.units), initializer="glorot_uniform",
                                   regularizer=self.kernel_regularizer)

        def bias(name):
            return self.add_weight(name=name, shape=(self.units,), initializer="zeros")

        self.w_r, self.w_g, self.w_b = kernel("w_r"), kernel("w_g"), kernel("w_b")
        self.b_r, self.b_g, self.c = bias("b_r"), bias("b_g"), bias("c")
        super().build(input_shape)

    def call(self, x):
        z_r = tf.matmul(x, self.w_r) + self.b_r
        z_g = tf.matmul(x, self.w_g) + self.b_g
        z_b = tf.matmul(tf.square(x), self.w_b)
        return self.activation(z_r * z_g + z_b + self.c)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(units=self.units,
                   activation=keras.activations.serialize(self.activation),
                   kernel_regularizer=regularizers.serialize(self.kernel_regularizer))
        return cfg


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
