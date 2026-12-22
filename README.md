# Telco Customer Churn Prediction

**One-line result:** A simple logistic model catches about 98% of customers who leave, and under reasonable business assumptions it earns about 54,000 per 1,000 customers against 49,500 for contacting everyone.

## The question

Which customers of a telecom company are likely to leave, why, and what is it worth for the company to act on it?

## Data

I used the Telco Customer Churn dataset from Kaggle, uploaded by BlastChar and commonly described as an IBM sample dataset. It has 7,043 customers and 21 columns, with a churn rate of 26.5%.

Important note: this is a public sample dataset, not real company data. Everything here is about the method, not about the real telecom industry. Please check the license on the Kaggle page before reusing the data.

## How I approached it

I started by understanding the data and fixing a small issue (11 blank TotalCharges values, all with tenure 0). Then I looked at how churn relates to the main features, tested the links with chi-square and Mann-Whitney tests, and split the data once into train and test with stratification.

I compared a logistic regression (with and without class weights) and a shallow XGBoost with 5-fold cross-validation on the training part only. All three landed within one standard deviation of each other, so I picked the simpler logistic model. Its probabilities were well calibrated (Brier score 0.1349), which matters for the cost calculation.

I chose a decision threshold by expected profit on the out-of-fold training predictions, keeping all assumptions labelled. Then I explained the model with SHAP and ran a fairness check. The test set was used exactly once, at the very end.

## Key results

**Models (5-fold CV on training, ROC-AUC):**
- Logistic, tuned: 0.8465
- XGBoost, tuned: 0.8503 (too close to justify the extra complexity)

**Test set (1,409 customers, touched once):**
- ROC-AUC: 0.8414
- PR-AUC: 0.6273
- At the chosen threshold (0.06): recall 97.9%, precision 36.9%, 70.3% of customers flagged

**Business value (assumptions clearly labelled):**
- Offer cost 20, success rate 30%, value = MonthlyCharges × 12
- Test profit per 1,000 customers: 54,012 (targeted) vs 49,534 (contact everyone) vs 0 (contact nobody)
- Sensitivity table in `reports/sensitivity_table.csv` shows how the answer moves when assumptions change. With a costly offer and low success rate, contacting everyone loses money while the model still earns.

**Charts and outputs** are in `reports/`: churn by contract, internet service, payment method, tenure band, monthly charges boxplot, calibration curve, profit curve, ROC/PR curves, confusion matrix, SHAP summary/bar/dependence plots, and the sensitivity table.

## The app

A Streamlit app lets you score one customer and see the churn probability plus the decision at the threshold.

Live app: https://telco-churn-mymuna.streamlit.app

![Streamlit app screenshot](reports/app_screenshot.png)

## How to run it

1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle (search "Telco Customer Churn BlastChar") and place it in `data/raw/`.
2. Create a virtual environment and install packages:
   - `uv venv --python 3.12`
   - `.venv\Scripts\Activate.ps1`
   - `uv pip install -r requirements.txt`
3. Run the notebooks in order: `01_data_understanding`, `02_eda`, `03_modeling`, `04_business_value`, `05_explainability`.
4. To rebuild the saved model: `python src/train_model.py`
5. To run the app locally: `streamlit run app/app.py`

## What this project does not show

This is a sample dataset, so the numbers only show how the method works. The model finds associations, not causes. At the chosen 6% threshold about 70% of customers are flagged, which is a lot of calls — a real company with limited capacity would need a higher threshold. Some features are correlated (tenure, MonthlyCharges, TotalCharges), so individual coefficients (and SHAP values for those features) should be read carefully. The "No internet service" labels in several columns are almost identical, so the model splits their effect evenly. Fairness gaps exist in precision between groups, mostly following their different base churn rates.

## What I would try next

- Try a cost-sensitive model or a lower contact capacity to see how the threshold changes.
- Add a calibration step if I move to a tree model, since tree probabilities tend to be less reliable.
- Test the model on newer data if the company had it, to see if the patterns hold over time.
