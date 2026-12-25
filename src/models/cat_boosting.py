from pathlib import Path
import joblib
import numpy as np
from catboost import CatBoostRegressor

from src.models.base import BaseModel

class CatBoostModel(BaseModel):

    def __init__(self, learning_rate=0.03, cat_features=None):
        super().__init__("CatBoost")

        self.cat_features = cat_features or []

        self.model = CatBoostRegressor(iterations=1000, learning_rate=learning_rate, depth=8,
                                       loss_function="MAE", verbose=False, allow_writing_files=False)

    def fit(self, X, y, eval_set, sample_weight, early_stopping_rounds=None):
        self.model.fit(X, y, eval_set=eval_set, cat_features=self.cat_features, sample_weight=sample_weight, early_stopping_rounds=early_stopping_rounds)
        return self

    def predict(self, X):
        return np.asarray(self.model.predict(X))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        self.model.save_model(str(path / "model.cbm"))

    def load(self, path):
        path = Path(path) / "model.cbm"

        self.model.load_model(str(path))
        return self