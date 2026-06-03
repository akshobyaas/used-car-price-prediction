# ─────────────────────────────────────────────────────────────────────────────
# Used Car Price Predictor
# Predicts the resale value of a used car using an XGBoost regression model
# trained on the CarDekho dataset.
#
# Developer: Akshobya (github.com/akshobyaas)
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="centered")

# Dynamically get the current year so Car_Age stays accurate over time.
# Previously hardcoded as 2025, which would drift and give wrong ages each year.
CURRENT_YEAR = datetime.now().year


# ─── Data Loading & Model Training ───────────────────────────────────────────
# @st.cache_resource ensures this function runs only ONCE per server session.
# The trained model and encoders are cached in memory so every user prediction
# doesn't re-train from scratch — which would be very slow.

@st.cache_resource
def load_and_train():
    # Load the raw CSV dataset
    df = pd.read_csv("dataset/car_data.csv")

    # Strip any accidental leading/trailing spaces from column names
    df.columns = df.columns.str.strip()

    # Remove duplicate rows and rows with missing values to ensure clean training data
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    # Extract the car brand from the full car name (e.g. "maruti swift" → "maruti").
    # Brand is one of the strongest predictors of resale value, so we keep it
    # as its own feature instead of discarding the Car_Name column entirely.
    if "Car_Name" in df.columns:
        df["Brand"] = df["Car_Name"].str.split().str[0]
        df.drop(columns=["Car_Name"], inplace=True)

    # Compute Car_Age from the purchase year.
    # Using CURRENT_YEAR (dynamic) instead of a hardcoded value like 2025
    # ensures the age stays correct as years go by.
    df["Car_Age"] = CURRENT_YEAR - df["Year"]

    # Label-encode all text (categorical) columns into numeric values.
    # XGBoost requires numeric input — e.g. "Petrol" → 2, "Diesel" → 0.
    # We store each encoder so we can apply the same mapping to user inputs later.
    encoders = {}
    for col in df.select_dtypes(include=["object"]).columns:
        enc = LabelEncoder()
        df[col] = enc.fit_transform(df[col].astype(str))
        encoders[col] = enc

    # Separate features (X) from the target variable (Selling_Price)
    X = df.drop(columns=["Selling_Price"])

    # Apply log1p transform to the target price.
    # Car prices are right-skewed (a few very expensive cars distort the scale).
    # Log-transforming compresses that skew so the model learns more evenly.
    # We reverse this with np.expm1() when displaying the final prediction.
    y = np.log1p(df["Selling_Price"])

    # Split into training (80%) and test (20%) sets.
    # random_state=42 ensures reproducible splits across runs.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Define the hyperparameter grid for tuning.
    # GridSearchCV will try every combination and pick the one with the best R² score.
    #   n_estimators  — number of decision trees in the ensemble
    #   max_depth     — how deep each tree can grow (controls overfitting)
    #   learning_rate — how much each new tree corrects the previous ones
    #   subsample     — fraction of training rows used per tree (adds randomness)
    param_grid = {
        "n_estimators":  [200, 300],
        "max_depth":     [4, 6],
        "learning_rate": [0.05, 0.1],
        "subsample":     [0.8, 1.0],
    }

    # Initialise the base XGBoost regressor
    xgb = XGBRegressor(random_state=42, verbosity=0)

    # GridSearchCV runs 3-fold cross-validation for every param combination.
    # n_jobs=-1 uses all available CPU cores to speed up the search.
    grid = GridSearchCV(xgb, param_grid, cv=3, scoring="r2", n_jobs=-1)

    # Show a spinner in the UI while tuning runs (only happens on the first load)
    with st.spinner("🔧 Tuning hyperparameters (first load only, results cached)…"):
        grid.fit(X_train, y_train)

    # Extract the best-performing model from the grid search
    best_model = grid.best_estimator_

    # Evaluate on the test set.
    # We reverse the log transform (expm1) to score in the original ₹ Lakhs scale.
    y_pred = np.expm1(best_model.predict(X_test))
    y_true = np.expm1(y_test)
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    score = r2_score(y_true, y_pred)
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))

    return best_model, encoders, score, mae, rmse, grid.best_params_


# ─── Page Header ─────────────────────────────────────────────────────────────

st.title("🚗 Used Car Price Predictor")
st.markdown("Fill in your car details below and get an instant price estimate.")
st.divider()

# Trigger training (or load from cache) and display the model accuracy score
try:
    model, encoders, score, mae, rmse, best_params = load_and_train()
    st.success(
        f"✅ Model trained  |  "
        f"R² Score: **{score:.2%}**  |  "
        f"MAE: **₹ {mae:.2f} L**  |  "
        f"RMSE: **₹ {rmse:.2f} L**"
    )

    # Show the winning hyperparameter combination in a collapsible section
    with st.expander("🔬 Best hyperparameters found"):
        st.json(best_params)

except FileNotFoundError:
    st.error("❌ Dataset not found. Place `car_data.csv` inside the `dataset/` folder.")
    st.stop()

st.markdown("### Enter Car Details")


# ─── Encoder Key Resolver ────────────────────────────────────────────────────
# Column names in CSV files can vary across dataset versions
# (e.g. "Seller_Type" vs "Selling_type"). This helper searches for a column
# encoder by trying multiple candidate names, case-insensitively.
# Returns the actual key found in the encoders dict, or None if not found.

def find_encoder(encoders, *candidates):
    lower_map = {k.lower(): k for k in encoders}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


# Resolve the actual column name for each categorical feature
fuel_key         = find_encoder(encoders, "Fuel_Type")
seller_key       = find_encoder(encoders, "Seller_Type", "Selling_type")
transmission_key = find_encoder(encoders, "Transmission")
owner_key        = find_encoder(encoders, "Owner")   # None if Owner is numeric (int)
brand_key        = find_encoder(encoders, "Brand")

# Fail fast if any required encoder is missing — prevents a confusing crash later
missing = [name for name, key in [
    ("Fuel_Type", fuel_key),
    ("Seller_Type / Selling_type", seller_key),
    ("Transmission", transmission_key),
    ("Brand", brand_key),
] if key is None]

if missing:
    st.error(f"❌ Could not find encoders for: {missing}. "
             f"Available columns: {list(encoders.keys())}")
    st.stop()


# ─── User Input Widgets ───────────────────────────────────────────────────────
# Laid out in two columns for a compact, readable form.

col1, col2 = st.columns(2)

with col1:
    # Current market price of the car when new (in Indian Lakhs ₹)
    present_price = st.number_input(
        "Showroom Price (Lakhs ₹)", min_value=0.5, max_value=100.0, value=5.0, step=0.5
    )

    # Total distance the car has been driven
    km_driven = st.number_input(
        "Kilometers Driven", min_value=500, max_value=500000, value=30000, step=1000
    )

    # Populate dropdowns directly from the LabelEncoder's known classes
    # so the options always match exactly what the model was trained on
    fuel_type = st.selectbox("Fuel Type", encoders[fuel_key].classes_)
    brand     = st.selectbox("Car Brand", sorted(encoders[brand_key].classes_))

with col2:
    # Dynamic max year — uses CURRENT_YEAR so the slider stays up to date
    # without needing a code change each year
    year = st.slider("Year of Purchase", min_value=2000, max_value=CURRENT_YEAR - 1, value=2019)

    seller_type  = st.selectbox("Seller Type", encoders[seller_key].classes_)
    transmission = st.selectbox("Transmission", encoders[transmission_key].classes_)

    # Owner count — how many previous owners the car has had.
    # If Owner was a text column in the CSV, use its encoder classes.
    # If it was numeric (int), offer [0, 1, 2, 3] directly.
    # We allow values like 2 even if not in training data — the model
    # can still generalise/interpolate to unseen owner counts.
    if owner_key:
        owner_display = st.selectbox("Number of Owners", [1, 2, 3, 4])
        owner = encoders[owner_key].transform([str(owner_display - 1)])[0]
    else:
        owner_display = st.selectbox("Number of Owners", [1, 2, 3, 4])
        owner = owner_display - 1

st.divider()


# ─── Prediction ──────────────────────────────────────────────────────────────

if st.button("🔍 Predict Selling Price", use_container_width=True, type="primary"):

    # Derive Car_Age from the selected year using the dynamic current year
    car_age = CURRENT_YEAR - year

    # Build the input row as a dictionary, encoding categorical values
    # using the same LabelEncoders fitted during training.
    # Key names must exactly match the column names the model was trained on.
    row = {
        "Year":           year,
        "Present_Price":  present_price,
        "Kms_Driven":     km_driven,
        fuel_key:         encoders[fuel_key].transform([fuel_type])[0],
        seller_key:       encoders[seller_key].transform([seller_type])[0],
        transmission_key: encoders[transmission_key].transform([transmission])[0],
        brand_key:        encoders[brand_key].transform([brand])[0],
        "Car_Age":        car_age,
    }

    # Handle Owner encoding — already encoded above during widget creation
    if owner_key:
        row[owner_key] = owner
    else:
        row["Owner"] = owner

    # Cast feature names to plain str to avoid np.str_ type mismatches
    # that can occur in some versions of scikit-learn/XGBoost.
    # reindex() aligns the dict into the exact column order the model expects.
    feature_cols = [str(f) for f in model.feature_names_in_]
    input_data = pd.DataFrame([row]).reindex(columns=feature_cols)

    # Safety check: if any column ended up as NaN it means there's a name
    # mismatch between the input dict and the model's expected features.
    # Catch it here with a clear message rather than silently predicting garbage.
    nan_cols = [c for c in input_data.columns if input_data[c].isnull().any()]
    if nan_cols:
        st.error(f"❌ Internal error: missing values in columns {nan_cols}. "
                 "Please report this bug.")
        st.stop()

    # Predict in log space (model was trained on log1p prices),
    # then reverse with expm1 to get the result back in ₹ Lakhs
    log_pred   = model.predict(input_data)[0]
    prediction = np.expm1(log_pred)

    # Display the result in a styled card
    st.markdown(
        f"""
        <div style='text-align:center; padding: 2rem; background: #f0f9f0;
             border-radius: 12px; border: 2px solid #4CAF50;'>
            <h2 style='color:#2e7d32; margin:0'>Estimated Selling Price</h2>
            <h1 style='color:#1b5e20; font-size: 3rem; margin: 0.5rem 0'>
                ₹ {prediction:.2f} Lakhs
            </h1>
            <p style='color:#555; margin:0'>
                XGBoost · Tuned via GridSearchCV · Trained on CarDekho data
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ─── Footer ──────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "Dataset: CarDekho · Model: XGBoost (tuned) · "
    "Improvements: Brand encoding, Year+Age, log target, GridSearchCV · "
    "Built with Streamlit"
)

# Developer credit footer with GitHub link
st.markdown(
    """
    <div style='text-align:center; padding: 0.5rem 0; color: #888; font-size: 0.85rem;'>&copy; 2026
        <a href='https://github.com/akshobyaas' target='_blank' style='color:#888;'>
             Akshobya
        </a>. All Rights Reserved.
    </div>
    """,
    unsafe_allow_html=True
)