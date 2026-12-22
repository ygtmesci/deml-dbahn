"""Adversarial validation: can a model tell training rows from val rows using only the features?

    python -m src.features.adversarial
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.features.build import build, feature_columns

tr, va = build("training"), build("val")

# Calendar features identify the day, not a data mismatch: training and val cover different
# days by construction, so they would separate the splits trivially.
CALENDAR = ["now_hour", "is_weekend"]
cols = [c for c in feature_columns(tr) if c not in CALENDAR]

# Same size order as val is enough for AUC; this also keeps it fast
tr = tr.sample(n=min(len(tr), 5 * len(va)), random_state=0)
df = pd.concat([tr.assign(is_val=0), va.assign(is_val=1)], ignore_index=True)
groups = df["now"].astype(str)   # rows of one `now` stay in the same fold


def encode_columns(df, cols):
    """All columns -> float64. Text columns become integer codes (NaN stays NaN)."""
    X = df[cols].copy()
    for c in cols:
        if not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])):
            codes, _ = pd.factorize(X[c])                  # -1 for missing
            X[c] = pd.Series(codes, index=X.index).replace(-1, np.nan)
        X[c] = X[c].astype("float64")
    return X


X_all = encode_columns(df, cols)       # encode once, so training and val share the same codes


def auc(feature_cols):
    X, y = X_all[feature_cols], df["is_val"]
    out = []
    for fit, test in StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0).split(X, y, groups):
        m = HistGradientBoostingClassifier(max_depth=4, max_iter=100, random_state=0)
        m.fit(X.iloc[fit], y.iloc[fit])
        out.append(roc_auc_score(y.iloc[test], m.predict_proba(X.iloc[test])[:, 1]))
    return np.mean(out)


print(f"all features:       AUC {auc(cols):.3f}")
print(f"horizon only:       AUC {auc(['horizon']):.3f}")
print("single feature AUC (one model per feature):")
for c in cols:
    print(f"  {c:30s} {auc([c]):.3f}")
print("AUC without one feature:")
for c in cols:
    print(f"  without {c:28s} {auc([x for x in cols if x != c]):.3f}")