"""Compare training and val feature tables: null share and quantiles per feature.

    python -m src.features.checks
"""
import pandas as pd
from src.features.build import build, feature_columns


def main():
    tr, va = build("training"), build("val")
    cols = feature_columns(tr)
    print("Null share")
    print(pd.DataFrame({"training": tr[cols].isna().mean(), "val": va[cols].isna().mean()}).round(3))
    num = [c for c in cols if pd.api.types.is_numeric_dtype(tr[c])]
    print("\nQuantiles (10/50/90%)")
    for c in num:
        q = [.1, .5, .9]
        print(c, tr[c].quantile(q).round(1).tolist(), va[c].quantile(q).round(1).tolist())
    print("\nHorizon mix")
    print(pd.DataFrame({"training": tr.horizon.value_counts(normalize=True),
                        "val": va.horizon.value_counts(normalize=True)}).round(3))


if __name__ == "__main__":
    main()
    