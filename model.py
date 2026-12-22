"""Load the Ahmedabad data, compare models and predict prices (in lakh rupees)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "data" / "ahmedabad.csv"
NUMERIC = ["area_sqft", "bhk", "bath", "floor", "age_years"]
FEATURES = ["locality"] + NUMERIC


def load_data():
    df = pd.read_csv(DATA).dropna().drop_duplicates()
    df["locality"] = df["locality"].str.strip()
    return df


def train():
    df = load_data()
    X = df[FEATURES].copy()
    X["area_sqft"] = X["area_sqft"].astype(float)
    y = np.log(df["price_lakhs"])          # log scale: errors become proportional
    folds = KFold(5, shuffle=True, random_state=42)
    candidates = {
        "Ridge regression": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient boosting": GradientBoostingRegressor(random_state=42),
    }
    scores, fitted = [], {}
    for name, estimator in candidates.items():
        prep = ColumnTransformer([
            ("locality", OneHotEncoder(handle_unknown="ignore"), ["locality"]),
            ("numbers", StandardScaler(), NUMERIC),
        ])
        pipe = make_pipeline(prep, estimator)
        pred = cross_val_predict(pipe, X, y, cv=folds)   # tested on unseen rows
        actual, guess = df["price_lakhs"], np.exp(pred)
        scores.append({"name": name, "r2": r2_score(actual, guess),
                       "mae": mean_absolute_error(actual, guess)})
        fitted[name] = (pipe.fit(X, y), y - pred)
    best = min(scores, key=lambda s: s["mae"])["name"]
    model, errors = fitted[best]
    low, high = np.quantile(errors, [0.1, 0.9])          # 80% of past errors
    return {"df": df, "model": model, "best": best, "scores": scores,
            "low": float(np.exp(low)), "high": float(np.exp(high))}


def predict(bundle, values):
    price = float(np.exp(bundle["model"].predict(pd.DataFrame([values])[FEATURES])[0]))
    return price, price * bundle["low"], price * bundle["high"]


if __name__ == "__main__":
    for s in train()["scores"]:
        print(f"{s['name']:<20} R2={s['r2']:.3f}  MAE={s['mae']:.1f} lakh")
