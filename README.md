# CVD risk prediction (research use only)

    pip install -r requirements.txt
    python test_workflow.py
    python train.py --data cardio_train.csv
    streamlit run ui.py          # form, explanation, graphs, report
    uvicorn api:app              # API, try it at /docs

Primary data: Kaggle "Cardiovascular Disease dataset" (sulianova), assumed from the 70,000 records.

## Second dataset
    python train.py --data cardio_train.csv --second other.csv --mapping mapping.json
mapping.json:

    {"sep": ",",
     "columns": {"Age": "age", "Sex": "sex", "Outcome": "cardio"},
     "values": {"sex": {"F": 0, "M": 1}}}

Target names: age (years), sex, height (cm), weight (kg), ap_hi, ap_lo, cholesterol, gluc (1-3),
smoke, alco, active, cardio (0/1).

## Integration check
Without shared patient IDs, rows cannot be linked. Joining by row order, or by matching on age and sex,
creates patients who do not exist. This code only stacks rows on shared columns, which assumes the same
outcome definition, units and a comparable population. Also report results per source, or keep the second
dataset for external validation.

## Differences to state in your write-up
- Uses 11 inputs plus derived features, not the paper's 32.
- Risk cut-offs (0.33, 0.66) are placeholders.
- Cholesterol and glucose are kept as ordered 1-3 values; binary fields as 0/1.
- Explanations show model behaviour, not causes. Probabilities are not checked for calibration.
