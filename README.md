# Used Car Price Predictor 🚗

Predicts the resale value of a used car using an **XGBoost regression model** trained on the CarDekho dataset.

https://used-car-price-prediction-ml.streamlit.app/

---

## Features

- XGBoost model tuned with GridSearchCV
- Brand extracted from car name as a feature
- Log-transform on target price for better accuracy
- Displays R² Score, MAE, and RMSE after training
- Owner count shown as 1–4 (maps correctly to model internals)

---

## Local Setup

### 1. Clone the repo
```bash
git clone https://github.com/akshobyaas/used-car-price-prediction.git
cd used-car-price-prediction
```

### 2. Download the dataset
- Go to: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho
- Download `car data.csv` → rename to `car_data.csv` → place inside a `dataset/` folder:
```
your-repo/
├── app.py
├── requirements.txt
├── README.md
└── dataset/
    └── car_data.csv
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The model trains automatically on first run, then results are cached for the session.

---

## Tech Stack

- [Streamlit](https://streamlit.io) — UI
- [XGBoost](https://xgboost.readthedocs.io) — regression model
- [scikit-learn](https://scikit-learn.org) — preprocessing & GridSearchCV
- Dataset: [CarDekho via Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)

---

*Built by [Akshobya](https://github.com/akshobyaas)*