import os
import pandas as pd
import streamlit as st
import cvd

st.title("Cardiovascular risk estimate")
st.caption("Research prototype. Not a diagnosis.")
b = cvd.load_bundle()
LEVEL = ["Normal", "Above normal", "Well above normal"]
yes = lambda label: int(st.checkbox(label))
r = {"age": st.number_input("Age (years)", 18, 100, 50),
     "sex": ["Female", "Male"].index(st.radio("Sex", ["Female", "Male"], horizontal=True)),
     "height": st.number_input("Height (cm)", 120, 220, 165),
     "weight": st.number_input("Weight (kg)", 30, 250, 70),
     "ap_hi": st.number_input("Systolic BP (mmHg)", 70, 250, 120),
     "ap_lo": st.number_input("Diastolic BP (mmHg)", 40, 150, 80),
     "cholesterol": LEVEL.index(st.selectbox("Cholesterol", LEVEL)) + 1,
     "gluc": LEVEL.index(st.selectbox("Glucose", LEVEL)) + 1,
     "smoke": yes("Smokes"), "alco": yes("Drinks alcohol"), "active": yes("Physically active")}

if st.button("Estimate risk"):
    if r["ap_hi"] <= r["ap_lo"]:
        st.error("Systolic pressure must be higher than diastolic. Check both values.")
        st.stop()
    out = cvd.predict(b, r)
    st.metric(f"{out['category']} risk (research-defined)", f"{out['probability']:.1%}")
    st.subheader("Change in estimate compared with typical values")
    st.bar_chart(pd.Series(out["contributions"]))
    report = "\n".join(["CVD risk report (research use only)", f"Model: {b['name']}",
        f"Inputs: {r}", f"Probability: {out['probability']:.1%}", f"Category: {out['category']}",
        f"Main contributions (not causal): {out['contributions']}"])
    st.download_button("Download report", report, "cvd_report.txt")

with st.expander("Model evaluation"):
    if os.path.exists("artifacts/metrics.csv"):
        st.dataframe(pd.read_csv("artifacts/metrics.csv"))
    for n in ["roc_curves", "confusion_matrix", "model_comparison", "feature_importance", "feature_groups"]:
        if os.path.exists(f"artifacts/{n}.png"):
            st.image(f"artifacts/{n}.png")
