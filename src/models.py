"""Models. Each one has:
    fit(X, y, weight) -> self      X: feature columns only (src.features.build.feature_columns)
    predict(X)        -> array     arrival delay in minutes
    params                         a dict, logged with every run

To add a model: write the class and add it to MODELS; it is then available to src.evaluate.
"""


class HorizonMedian:
    """Example model: the median training delay per horizon."""
    params = {}

    def fit(self, X, y, weight):
        self.medians = y.groupby(X["horizon"]).median()
        self.overall = float(y.median())
        return self

    def predict(self, X):
        return X["horizon"].map(self.medians).fillna(self.overall).to_numpy(dtype=float)


MODELS = {"horizon_median": HorizonMedian}
