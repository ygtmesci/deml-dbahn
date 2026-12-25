import numpy as np
import pandas as pd
from src.features.build import *
from src.models.baseline import MedianBaseline
from src.models.cat_boosting import CatBoostModel
from src.models.xg_boosting import XGBoostModel
from src.models.light_boosting import LightGBMModel

tr, va = build("training"), build("val")
cols = feature_columns(tr)
CAT = ["train_category", "target_station_cat", "last_station_cat"]

def make_X(df):
    X = df[cols].copy()
    for c in cols:
        if c in CAT:
            s = X[c]
            if pd.api.types.is_numeric_dtype(s):
                s = s.astype("Int64")
            X[c] = s.astype("string").fillna("missing").astype(str)
        else:
            X[c] = X[c].astype("float64")
    return X

X_tr, X_va = make_X(tr), make_X(va)
y_tr, y_va = tr["delay_min"].astype(float), va["delay_min"].astype(float)
w_tr = tr["weight"]

base = MedianBaseline(group_columns=["horizon"]).fit(X_tr, y_tr)
xgboost_model = XGBoostModel(cat_features=CAT)
lightgbm_model = LightGBMModel(cat_features=CAT)
catboost_model = CatBoostModel(cat_features=CAT)

models = [xgboost_model, lightgbm_model, catboost_model]

for model in models:
    model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=(X_va, y_va), early_stopping_rounds=100)

for m in (base, xgboost_model, lightgbm_model, catboost_model):
    print(m.model_name, np.mean(np.abs(y_va - m.predict(X_va))))

for model in models:
    weights_dir = Path("weights") / model.model_name
    weights_dir.mkdir(parents=True, exist_ok=True)

    model.save(weights_dir)
