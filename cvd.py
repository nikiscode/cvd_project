"""Data loading, cleaning, features, preprocessing and prediction."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

TARGET = "cardio"
CLINICAL = ["age", "sex", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc"]
LIFESTYLE = ["smoke", "alco", "active"]
BINARY = ["sex", "smoke", "alco", "active"]
# Research-defined cut-offs: replace with the values in your paper.
LOW, HIGH = 0.33, 0.66

def load_primary(path):
    """Kaggle cardio_train.csv: ';' separated, age in days, gender 1=F 2=M."""
    d = pd.read_csv(path, sep=";").drop(columns="id", errors="ignore")
    d["age"] = d["age"] / 365.25
    d["sex"] = d.pop("gender") - 1
    return d

def load_second(path, mapping_path):
    m = json.load(open(mapping_path))
    d = pd.read_csv(path, sep=m.get("sep", ",")).rename(columns=m["columns"])
    for col, values in m.get("values", {}).items():
        d[col] = d[col].astype(str).map(values)
    return d[[c for c in CLINICAL + LIFESTYLE + [TARGET] if c in d]]

def integrate(a, b):
    """Stack rows on shared columns. No patient IDs exist, so never join side by side."""
    shared = [c for c in a.columns if c in b.columns]
    assert TARGET in shared, "Both datasets need the same outcome definition"
    return pd.concat([a[shared].assign(source=0), b[shared].assign(source=1)], ignore_index=True)

def clean(d):
    d = d.drop_duplicates().dropna(subset=[TARGET]).copy()
    limits = {"age": (18, 100), "height": (120, 220), "weight": (30, 250),
              "ap_hi": (70, 250), "ap_lo": (40, 150)}
    for col, (lo, hi) in limits.items():
        if col in d:
            d[col] = d[col].where(d[col].between(lo, hi))
    if {"ap_hi", "ap_lo"} <= set(d):
        d.loc[d.ap_hi <= d.ap_lo, ["ap_hi", "ap_lo"]] = np.nan
    return d.reset_index(drop=True)

def engineer(x):
    x = x.copy()
    has = lambda *c: set(c) <= set(x.columns)
    if has("height", "weight"):
        x["bmi"] = x.weight / (x.height / 100) ** 2
    if has("ap_hi", "ap_lo"):
        x["pulse_pressure"] = x.ap_hi - x.ap_lo
        x["map"] = x.ap_lo + x.pulse_pressure / 3
        x["hypertension"] = ((x.ap_hi >= 140) | (x.ap_lo >= 90)).astype(int)
    if has("age", "ap_hi"):
        x["age_x_sbp"] = x.age * x.ap_hi
    if has("age", "cholesterol"):
        x["age_x_chol"] = x.age * x.cholesterol
    if has("bmi", "age"):
        x["bmi_x_age"] = x.bmi * x.age
    if has("cholesterol", "gluc"):
        x["chol_x_gluc"] = x.cholesterol * x.gluc
    if has("smoke", "alco", "active"):
        x["lifestyle_risk"] = x.smoke + x.alco + (1 - x.active)
    return x

def build(model, cols):
    """Impute raw values, derive features, standardise. All fitted on training data only."""
    mode = [c for c in cols if c in BINARY + ["cholesterol", "gluc"]]
    median = [c for c in cols if c not in mode]
    impute = ColumnTransformer(
        [("median", SimpleImputer(strategy="median"), median),
         ("mode", SimpleImputer(strategy="most_frequent"), mode)],
        verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([("impute", impute), ("features", FunctionTransformer(engineer)),
                     ("scale", StandardScaler()), ("model", model)])

def category(p):
    return "Low" if p < LOW else "Medium" if p < HIGH else "High"

def predict(bundle, record):
    cols = bundle["columns"]
    x = pd.DataFrame([{c: record.get(c) for c in cols}], dtype=float)
    pipe = bundle["pipeline"]
    p = float(pipe.predict_proba(x)[0, 1])
    effects = {}
    for c in cols:  # change in risk compared with a typical training value
        y = x.copy()
        y[c] = bundle["typical"][c]
        effects[c] = round(p - float(pipe.predict_proba(y)[0, 1]), 4)
    top = dict(sorted(effects.items(), key=lambda kv: -abs(kv[1]))[:5])
    return {"probability": round(p, 4), "category": category(p), "contributions": top}

def load_bundle(path="artifacts/model.joblib"):
    return joblib.load(path)
