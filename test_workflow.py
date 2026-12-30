"""End-to-end check on synthetic data. The scores it prints are meaningless."""
import os, tempfile
import numpy as np
import pandas as pd
import cvd, train

rng = np.random.default_rng(0)
n = 800
sbp = rng.normal(128, 18, n).round()
d = pd.DataFrame({"id": range(n), "age": rng.integers(30*365, 65*365, n), "gender": rng.integers(1, 3, n),
    "height": rng.normal(165, 8, n), "weight": rng.normal(74, 12, n), "ap_hi": sbp, "ap_lo": sbp - 45,
    "cholesterol": rng.integers(1, 4, n), "gluc": rng.integers(1, 4, n), "smoke": rng.integers(0, 2, n),
    "alco": rng.integers(0, 2, n), "active": rng.integers(0, 2, n)})
d["cardio"] = (sbp + rng.normal(0, 15, n) > 130).astype(int)
tmp = tempfile.mkdtemp()
d.to_csv(f"{tmp}/s.csv", sep=";", index=False)
train.main(f"{tmp}/s.csv", out=f"{tmp}/a")
b = cvd.load_bundle(f"{tmp}/a/model.joblib")
out = cvd.predict(b, {"age": 55, "sex": 1, "ap_hi": 160, "ap_lo": 100})  # missing fields imputed
assert 0 <= out["probability"] <= 1 and out["category"] in {"Low", "Medium", "High"}
assert os.path.exists(f"{tmp}/a/feature_groups.png")
print("PASS", out)
