# Student Placement Prediction ML

Builds a logistic regression classifier to estimate placement outcomes from synthetic academic features.

## Data
`data/sample.csv` is synthetic, generated for demonstration; results are not real-world validation.

## Method
Stratified holdout, scaling inside pipeline, logistic regression, classification metrics.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python analysis.py
```
Run the notebook from the repository root.
For the optional interface: `streamlit run app.py`.

## Demonstration results
```text
              precision    recall  f1-score   support

           0       0.79      0.76      0.78        66
           1       0.82      0.85      0.83        84

    accuracy                           0.81       150
   macro avg       0.80      0.80      0.80       150
weighted avg       0.81      0.81      0.81       150

```
![Generated chart](outputs/confusion_matrix.png)

## Limitations
Synthetic data only; do not interpret results as verified business or hiring outcomes.

## Portfolio description
Builds a logistic regression classifier to estimate placement outcomes from synthetic academic features.

## Interview preparation
**Why split data?** To evaluate on unseen examples.

**Why scaling?** To put features on comparable scales.
