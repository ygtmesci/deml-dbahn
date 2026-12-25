import numpy as np
from collections import defaultdict
import pandas as pd
import joblib

from src.models.base import BaseModel

class MedianBaseline(BaseModel):

    def __init__(self, group_columns=None):
        super().__init__("MedianBaseline")
        self.group_columns = group_columns or []
        self.medians = {}
        self.global_median = 0.0

    def fit(self, X, y):

        self.global_median = float(np.median(y))

        if self.group_columns:
            temp = X[self.group_columns].copy()
            temp["_target"] = y

            medians = temp.groupby(self.group_columns, observed=True)["_target"].median()
            self.medians = {k if isinstance(k, tuple) else (k,): v for k, v in medians.to_dict().items()}

        return self

    def predict(self, X):
        if not self.group_columns:
            return np.full(len(X), self.global_median)

        keys = X[self.group_columns].itertuples(index=False, name=None)

        return np.array([self.medians.get(key, self.global_median) for key in keys])

    def save(self, path):
        joblib.dump(self, path)

    def load(self, path):
        loaded = joblib.load(path)
        self.__dict__.update(loaded.__dict__)
        return self