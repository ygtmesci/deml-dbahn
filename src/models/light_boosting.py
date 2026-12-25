from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor, early_stopping

from src.models.base import BaseModel

class LightGBMModel(BaseModel):

    def __init__(self, learning_rate=0.03, cat_features=None):
        super().__init__("LightGBM")

        self.cat_features = cat_features or []
        self.categories = {}

        self.model = LGBMRegressor(objective="mae", n_estimators=3000, learning_rate=learning_rate,
                                   num_leaves=63, min_child_samples=100, verbose=-1)
        
    def _prepare(self, X):
        X = X.copy()

        for c in self.cat_features:
            known = X[c].where(X[c].isin(self.categories[c]))
            X[c] = known.astype(pd.CategoricalDtype(self.categories[c]))

        return X

    def fit(self, X, y, eval_set, sample_weight, early_stopping_rounds=None):
        self.categories = {c: sorted(X[c].unique()) for c in self.cat_features}
        X_val, y_val = eval_set
        self.model.fit(self._prepare(X), y, eval_X = self._prepare(X_val), eval_y = y_val,
                       sample_weight=sample_weight, callbacks=[early_stopping(100, verbose=False)])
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
        