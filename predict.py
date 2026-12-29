"""Predict median house value with the trained model. Run train_model.py first."""
import argparse

import joblib
import pandas as pd

from train_model import add_features


def main():
    p = argparse.ArgumentParser(description="Predict house price")
    p.add_argument("--med-inc", type=float, default=5.0, help="median income ($10k units)")
    p.add_argument("--house-age", type=float, default=20)
    p.add_argument("--ave-rooms", type=float, default=5.5)
    p.add_argument("--ave-bedrms", type=float, default=1.1)
    p.add_argument("--population", type=float, default=1200)
    p.add_argument("--ave-occup", type=float, default=3.0)
    p.add_argument("--latitude", type=float, default=34.05)
    p.add_argument("--longitude", type=float, default=-118.25)
    p.add_argument("--model", default="models/house_price_model.joblib")
    args = p.parse_args()
    saved = joblib.load(args.model)
    row = pd.DataFrame([{
        "MedInc": args.med_inc, "HouseAge": args.house_age,
        "AveRooms": args.ave_rooms, "AveBedrms": args.ave_bedrms,
        "Population": args.population, "AveOccup": args.ave_occup,
        "Latitude": args.latitude, "Longitude": args.longitude,
    }])
    row = add_features(row)[saved["columns"]]
    print(f"Predicted median house value: ${saved['model'].predict(row)[0]:,.0f}")


if __name__ == "__main__":
    main()
