from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from src.models.base import BaseModel

class XGBoostModel(BaseModel):

    def __init__(self, learning_rate=0.03, cat_features=None):
        super().__init__("XGBoost")

        self.cat_features = cat_features or []
        self.categories = {}

        self.model = XGBRegressor(objective="reg:absoluteerror", eval_metric="mae", n_estimators=3000,
                        learning_rate=learning_rate, max_depth=8, min_child_weight=20,
                        tree_method="hist", enable_categorical=True)

    def _prepare(self, X):
        X = X.copy()

        for c in self.cat_features:
            known = X[c].where(X[c].isin(self.categories[c]))
            X[c] = known.astype(pd.CategoricalDtype(self.categories[c]))

        return X

    def fit(self, X, y, eval_set, sample_weight, early_stopping_rounds=None):
        self.categories = {c: sorted(X[c].dropna().unique()) for c in self.cat_features}

        X_val, y_val = eval_set
        eval_set = [(self._prepare(X_val), y_val)]
        self.model.fit(self._prepare(X), y, eval_set=eval_set, verbose=False, sample_weight=sample_weight)
        
        return self

    def predict(self, X):
        return self.model.predict(self._prepare(X))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self, path / "model.joblib")

    def load(self, path):
        path = Path(path) / "model.joblib"

        self.__dict__.update(joblib.load(path).__dict__)
        return self
