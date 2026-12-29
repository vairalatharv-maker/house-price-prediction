# House Price Prediction

A machine learning regression project that predicts median house value from property and location features — median income, house age, rooms, occupancy, latitude and longitude — using Python and scikit-learn on the real California Housing dataset (20,640 districts).

## Highlights
- Real dataset loaded directly via `fetch_california_housing` — no manual download needed
- Feature engineering: rooms per household, bedrooms ratio, population per household
- Model comparison: Ridge Regression vs Random Forest vs Gradient Boosting
- Evaluation with MAE, RMSE and R² on a held-out test set (80/20 split)
- Best model automatically selected and saved with `joblib`
- Command-line prediction script for new property inputs

## Tech Stack
Python · pandas · NumPy · scikit-learn · joblib

## Project Structure
```
house-price-prediction/
├── train_model.py     # data loading, feature engineering, training, evaluation
├── predict.py         # CLI to predict median house value
└── requirements.txt
```

## How to Run
```bash
pip install -r requirements.txt
python train_model.py
python predict.py --med-inc 5.0 --house-age 20 --ave-rooms 5.5 --latitude 34.05 --longitude -118.25
```

## Dataset
California Housing dataset (1990 U.S. Census, via scikit-learn). Features: `MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude`. Target: median house value, converted from $100k units to dollars.

## Approach
1. Load data and engineer ratio features
2. Scale features inside a scikit-learn `Pipeline`
3. Train three regressors, compare MAE / RMSE / R², keep the best by R²
4. Persist the pipeline plus feature column order for consistent inference

## Author
Atharv Vijay Vairal — Final-year BE IT (2027) · Python · SQL · Machine Learning
