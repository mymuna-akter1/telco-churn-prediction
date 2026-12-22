"""Train the final churn model and save it to models/churn_model.joblib."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]

df = pd.read_csv(BASE_DIR / "data" / "processed" / "cleaned.csv")
X = df.drop(columns=["customerID", "gender", "Churn"])
y = df["Churn"]

# Same split as notebooks 03-05
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# Tuned logistic from Phase 5 (best C = 14.5282)
model = Pipeline([
    ("pre", pre),
    ("model", LogisticRegression(max_iter=1000, C=14.5282)),
])

model.fit(X_train, y_train)
joblib.dump(model, BASE_DIR / "models" / "churn_model.joblib")
print("Model saved to models/churn_model.joblib")

# Quick sanity check
sample = X_test.iloc[[0]]
proba = model.predict_proba(sample)[0, 1]
print(f"Sample prediction: {proba:.3f} (actual churn: {y_test.iloc[0]})")

# Record library versions used for training
with open(BASE_DIR / "models" / "model_versions.txt", "w") as f:
    f.write(f"python=={sys.version.split()[0]}\n")
    f.write(f"scikit-learn=={sklearn.__version__}\n")
    f.write(f"xgboost=={xgboost.__version__}\n")
    f.write(f"shap=={shap.__version__}\n")
    f.write(f"pandas=={pd.__version__}\n")
    f.write(f"numpy=={np.__version__}\n")
    f.write(f"joblib=={joblib.__version__}\n")
print("Versions written to models/model_versions.txt")