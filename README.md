# Used Car Price Predictor 🚗

Predicts the resale value of a used car using an **XGBoost regression model** trained on the CarDekho dataset.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)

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
git clone https://github.com/akshobyaas/<repo-name>.git
cd <repo-name>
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

## Hosting on Streamlit Cloud

1. Push this repo to GitHub (without the `dataset/` folder — see note below)
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Connect your GitHub repo and set **Main file path** to `app.py`
4. Deploy!

> ⚠️ **Dataset note:** Streamlit Cloud cannot access Kaggle directly.  
> You must commit `dataset/car_data.csv` to your repo for the hosted app to work.  
> The file is ~1.5 MB so it's fine to include in git.

---

## Tech Stack

- [Streamlit](https://streamlit.io) — UI
- [XGBoost](https://xgboost.readthedocs.io) — regression model
- [scikit-learn](https://scikit-learn.org) — preprocessing & GridSearchCV
- Dataset: [CarDekho via Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)

---

*Built by [Akshobya](https://github.com/akshobyaas)*