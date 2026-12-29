"""House Price Prediction - training pipeline.

Uses the real California Housing dataset (scikit-learn, 20,640 districts)
to predict median house value from location, income, rooms and occupancy
features. Compares Ridge, Random Forest and Gradient Boosting, evaluates
with MAE / RMSE / R2, and saves the best pipeline.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def add_features(df):
    df = df.copy()
    df["rooms_per_household"] = df["AveRooms"]
    df["bedrooms_ratio"] = df["AveBedrms"] / df["AveRooms"]
    df["population_per_household"] = df["AveOccup"]
    return df


def main():
    parser = argparse.ArgumentParser(description="Train house price model")
    parser.add_argument("--out", default="models/house_price_model.joblib")
    args = parser.parse_args()

    data = fetch_california_housing(as_frame=True)
    df = add_features(data.frame)
    # Target is in units of $100,000; convert to dollars.
    y = df["MedHouseVal"] * 100_000
    X = df.drop(columns=["MedHouseVal"])
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features")
    print(X.describe().round(2).to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }
    best_name, best_pipe, best_r2 = None, None, -np.inf
    for name, model in candidates.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        r2 = r2_score(y_test, pred)
        print(f"{name:18s} MAE=${mean_absolute_error(y_test, pred):10,.0f}  "
              f"RMSE=${mean_squared_error(y_test, pred) ** 0.5:10,.0f}  R2={r2:.4f}")
        if r2 > best_r2:
            best_name, best_pipe, best_r2 = name, pipe, r2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_pipe, "columns": list(X.columns)}, out)
    print(f"Best model: {best_name} (R2={best_r2:.4f}) saved to {out}")


if __name__ == "__main__":
    main()
