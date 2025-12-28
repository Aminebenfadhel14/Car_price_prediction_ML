import pickle
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score


DATA_PATH = "dataSetFull.csv"
MODEL_PATH = "model.pkl"

TOP_K_FEATURES = 10
RANDOM_STATE = 42


def hard_nanify(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove pandas pd.NA everywhere (including string dtype).
    Only np.nan represents missing.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.astype("object").where(pd.notna(df), np.nan)
    return df


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # 🚫 ELIMINATE PRICE_EUR COMPLETELY
    if "price_eur" in df.columns:
        df = df.drop(columns=["price_eur"])

    df = hard_nanify(df)

    # Strip whitespace in common text columns
    for col in ["location", "city", "governorate", "state"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df.loc[df[col].str.lower() == "nan", col] = np.nan

    # Force numeric conversion for known numeric columns
    numeric_like = [
        "price_tnd", "Area", "pieces", "room", "bathroom",
        "latt", "long", "distance_to_capital"
    ]
    for col in numeric_like:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Handle age if present: "30-50" -> 40
    if "age" in df.columns:
        def parse_age(x):
            if x is None or (isinstance(x, float) and np.isnan(x)):
                return np.nan
            s = str(x).strip()
            if s.lower() == "nan" or s == "":
                return np.nan
            if "-" in s:
                parts = s.replace(" ", "").split("-")
                try:
                    a = float(parts[0])
                    b = float(parts[1])
                    return (a + b) / 2.0
                except Exception:
                    return np.nan
            try:
                return float(s)
            except Exception:
                return np.nan

        df["age"] = df["age"].apply(parse_age)

    # Binary columns -> numeric
    binary_cols = [
        "garage", "garden", "concierge", "beach_view", "mountain_view",
        "pool", "elevator", "furnished", "equipped_kitchen",
        "central_heating", "air_conditioning"
    ]
    for col in binary_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Final sweep: kill pd.NA again
    df = hard_nanify(df)
    return df


def choose_target(df: pd.DataFrame) -> str:
    if "price_tnd" not in df.columns:
        raise ValueError("price_tnd column is required as target")
    return "price_tnd"


def split_feature_types(df: pd.DataFrame, features: List[str]) -> Tuple[List[str], List[str]]:
    """
    Decide numeric vs categorical robustly.
    If >=80% values can be numeric -> treat numeric.
    """
    numeric_features = []
    categorical_features = []

    for c in features:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            numeric_features.append(c)
            continue

        coerced = pd.to_numeric(s, errors="coerce")
        numeric_ratio = coerced.notna().mean()
        if numeric_ratio >= 0.8:
            df[c] = coerced
            numeric_features.append(c)
        else:
            categorical_features.append(c)

    return numeric_features, categorical_features


def build_pipeline(df: pd.DataFrame, features: List[str]) -> Tuple[Pipeline, Dict[str, Any]]:
    X = df[features].copy()

    num_feats, cat_feats = split_feature_types(df, features)

    # Ensure categorical cols are pure strings with np.nan for missing
    for c in cat_feats:
        X[c] = X[c].where(pd.notna(X[c]), np.nan)
        X[c] = X[c].astype(str)
        X.loc[X[c].str.lower() == "nan", c] = np.nan

    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_feats),
            ("cat", cat_pipe, cat_feats),
        ],
        remainder="drop"
    )

    model = RandomForestRegressor(
        n_estimators=500,
        max_depth=22,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    pipe = Pipeline(steps=[("preprocess", pre), ("model", model)])

    categories_map = {}
    for c in cat_feats:
        vals = df[c].dropna().astype(str).unique().tolist()
        categories_map[c] = sorted(vals)[:200]

    meta = {
        "selected_features": features,
        "numeric_features": num_feats,
        "categorical_features": cat_feats,
        "categories_map": categories_map,
    }
    return pipe, meta


def select_top_features(df: pd.DataFrame, target: str) -> List[str]:
    # Use only specified features: Area, Governorate, Pieces
    selected = ["Area", "governorate", "pieces"]
    
    # Verify all features exist in dataframe
    missing = [f for f in selected if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features in data: {missing}")
    
    return selected


def main():
    df = load_and_clean(DATA_PATH)

    target = choose_target(df)

    # Drop rows with missing/invalid target
    df = df.dropna(subset=[target]).reset_index(drop=True)
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df.dropna(subset=[target]).reset_index(drop=True)
    df = df[df[target] > 0].reset_index(drop=True)

    # Feature selection
    selected = select_top_features(df, target)

    # Train final model using only selected features
    pipe, meta = build_pipeline(df, selected)
    meta.update({"target_col": target, "task_type": "regression"})

    X = df[selected].copy()
    y = df[target].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"[OK] Target: {target}")
    print(f"[OK] Selected features: {selected}")
    print(f"[OK] Test MAE: {mae:.2f}")
    print(f"[OK] Test R2 : {r2:.4f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"pipeline": pipe, "meta": meta}, f)

    print(f"[OK] Saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
