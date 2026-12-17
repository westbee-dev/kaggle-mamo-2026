"""Generate final Kaggle submission:
0.65 * HuberRegressor (04_linear_final.ipynb, ШТ / НЕ ШТ)
+ 0.35 * bagged HistGradientBoostingRegressor (03_boosting_models.ipynb, raw y, with cutoff_month, min_samples_leaf=10).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from evaluate_sku import (
    _get_month_columns,
    compute_mase_per_sku,
    compute_wape,
    split_history,
)


DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_PATH = Path(__file__).resolve().parent / "submission.csv"
TARGET_MONTHS = ["2021-12", "2022-01", "2022-02"]
CUTOFFS = ["2020-11", "2021-02", "2021-05", "2021-08"]
W_LINEAR = 0.55

FEATURE_COLS_BOOST = [
    "unit_encoded", "lag_1", "lag_2", "lag_3", "lag_6",
    "lag_10", "lag_11", "lag_12",
    "rolling_mean_3", "rolling_mean_12",
    "roll_med_3", "roll_med_12", "roll_std_12",
    "zero_share_12", "trend_3_12", "cutoff_month",
]

HGB_CONFIGS = [
    dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=31, min_samples_leaf=10, l2_regularization=1.0, random_state=1),
    dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=2.0, random_state=42),
    dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=63, min_samples_leaf=10, l2_regularization=1.0, random_state=123),
    dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=23, min_samples_leaf=10, l2_regularization=1.5, random_state=7),
    dict(learning_rate=0.03, max_iter=300, max_leaf_nodes=45, min_samples_leaf=10, l2_regularization=0.5, random_state=99),
]


def make_fourier_features(month_nums: np.ndarray, n_harmonics: int = 2) -> np.ndarray:
    cols = []
    for k in range(1, n_harmonics + 1):
        cols.append(np.sin(2 * np.pi * k * month_nums / 12))
        cols.append(np.cos(2 * np.pi * k * month_nums / 12))
    return np.column_stack(cols)


def get_fourier_curve(history: pd.DataFrame, n_harmonics: int = 2):
    hist_months = _get_month_columns(history)
    y = history[hist_months].sum().to_numpy(dtype=float)
    m_nums = np.array([int(col.split("-")[1]) for col in hist_months])

    reg = LinearRegression()
    reg.fit(make_fourier_features(m_nums, n_harmonics), y)

    curve = {
        m: max(float(reg.predict(make_fourier_features(np.array([m]), n_harmonics))[0]), 1.0)
        for m in range(1, 13)
    }
    avg_curve = float(np.mean(list(curve.values())))
    return curve, avg_curve


def make_linear_features(history: pd.DataFrame, c: int, curve: dict[int, float], avg_curve: float) -> pd.DataFrame:
    month_cols = _get_month_columns(history)
    m_num = int(month_cols[c].split("-")[1])
    next_3_m = [((m_num + k - 1) % 12) + 1 for k in [1, 2, 3]]
    mult_3m = sum(curve[m] for m in next_3_m) / (3 * avg_curve)

    win12 = history[month_cols[c - 11 : c + 1]]
    mean_12_sum = win12.mean(axis=1) * 3

    return pd.DataFrame({
        "last_known": history[month_cols[c]],
        "lag_12_sum": history[month_cols[c + 1 - 12 : c + 4 - 12]].sum(axis=1),
        "mean_12_sum": mean_12_sum,
        "mean_3_sum": history[month_cols[c - 2 : c + 1]].sum(axis=1),
        "sin_m": np.sin(2 * np.pi * m_num / 12),
        "cos_m": np.cos(2 * np.pi * m_num / 12),
        "seasonal_expected_3m": mean_12_sum * mult_3m,
        "zero_share_12": (win12 == 0).mean(axis=1),
    })


def build_train_stack(history: pd.DataFrame, curve: dict[int, float], avg_curve: float):
    hist_months = _get_month_columns(history)
    X_list, y_list, mask_list = [], [], []
    sht_mask = (history["unit"] == "ШТ").to_numpy()

    for c in range(11, len(hist_months) - 3):
        X_list.append(make_linear_features(history, c, curve, avg_curve))
        y_list.append(history[hist_months[c + 1 : c + 4]].sum(axis=1))
        mask_list.append(sht_mask)

    return (
        pd.concat(X_list, ignore_index=True),
        pd.concat(y_list, ignore_index=True),
        np.concatenate(mask_list),
    )


def predict_linear(history: pd.DataFrame, target_months: list[str]) -> pd.DataFrame:
    hist_months = _get_month_columns(history)
    curve, avg_curve = get_fourier_curve(history, n_harmonics=1)
    X_tr, y_tr, m_tr = build_train_stack(history, curve, avg_curve)

    pipe_sht = Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=1000))])
    pipe_other = Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=1000))])
    pipe_sht.fit(X_tr[m_tr], y_tr[m_tr])
    pipe_other.fit(X_tr[~m_tr], y_tr[~m_tr])

    X_te = make_linear_features(history, len(hist_months) - 1, curve, avg_curve)
    sht_mask = (history["unit"] == "ШТ").to_numpy()
    pred_3m = np.zeros(len(history))
    pred_3m[sht_mask] = np.clip(pipe_sht.predict(X_te[sht_mask]), 0, None)
    pred_3m[~sht_mask] = np.clip(pipe_other.predict(X_te[~sht_mask]), 0, None)

    target_nums = [int(tm.split("-")[1]) for tm in target_months]
    w_raw = np.array([curve[m] for m in target_nums], dtype=float)
    weights = w_raw / w_raw.sum()

    preds = []
    for j, tm in enumerate(target_months):
        preds.append(
            pd.DataFrame({
                "id": history["sku"].astype(str) + "_" + tm,
                "pred_linear": pred_3m * weights[j],
            })
        )
    return pd.concat(preds, ignore_index=True)


def extract_boost_features(history: pd.DataFrame, encoder: OrdinalEncoder) -> pd.DataFrame:
    month_cols = _get_month_columns(history)
    features = pd.DataFrame(index=history.index)
    features["sku"] = history["sku"]
    features["unit_encoded"] = encoder.transform(history[["unit"]]).ravel().astype(int)

    features["lag_1"] = history[month_cols[-1]]
    features["lag_2"] = history[month_cols[-2]]
    features["lag_3"] = history[month_cols[-3]]
    features["lag_6"] = history[month_cols[-6]]
    features["lag_10"] = history[month_cols[-10]]
    features["lag_11"] = history[month_cols[-11]]
    features["lag_12"] = history[month_cols[-12]]

    vals_3 = history[month_cols[-3:]].to_numpy(dtype=float)
    vals_12 = history[month_cols[-12:]].to_numpy(dtype=float)

    features["rolling_mean_3"] = vals_3.mean(axis=1)
    features["rolling_mean_12"] = vals_12.mean(axis=1)
    features["roll_med_3"] = np.median(vals_3, axis=1)
    features["roll_med_12"] = np.median(vals_12, axis=1)
    features["roll_std_12"] = vals_12.std(axis=1)
    features["zero_share_12"] = (vals_12 == 0).mean(axis=1)
    features["trend_3_12"] = features["rolling_mean_3"] / (features["rolling_mean_12"] + 1.0)
    features["cutoff_month"] = int(month_cols[-1].split("-")[1])
    return features


def predict_boosting(history: pd.DataFrame, target_months: list[str]) -> pd.DataFrame:
    hist_months = _get_month_columns(history)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(history[["unit"]])

    train_X_list, train_y_list = [], []
    for i in range(11, len(hist_months) - 3):
        hist_slice = history.drop(columns=hist_months[i + 1 :])
        train_X_list.append(extract_boost_features(hist_slice, encoder)[FEATURE_COLS_BOOST].values)
        train_y_list.append(history[hist_months[i + 1 : i + 4]].values)

    X_train_pool = np.vstack(train_X_list)
    y_train_pool = np.vstack(train_y_list)
    X_val_pool = extract_boost_features(history, encoder)[FEATURE_COLS_BOOST].values

    preds = []
    for cfg in HGB_CONFIGS:
        model = MultiOutputRegressor(HistGradientBoostingRegressor(loss="absolute_error", **cfg))
        model.fit(X_train_pool, y_train_pool)
        preds.append(np.clip(model.predict(X_val_pool), a_min=0.0, a_max=None))
    y_pred = np.mean(preds, axis=0)

    preds_wide = pd.DataFrame(y_pred, columns=target_months)
    preds_wide["sku"] = history["sku"]
    preds_melted = preds_wide.melt(
        id_vars="sku", value_vars=target_months, var_name="month", value_name="pred_boost"
    )
    preds_melted["id"] = preds_melted["sku"].astype(str) + "_" + preds_melted["month"]
    return preds_melted[["id", "pred_boost"]]


def run_cv_and_loco(train: pd.DataFrame) -> None:
    all_months = _get_month_columns(train)
    oof = {}
    wapes, mases = [], []
    for cutoff in CUTOFFS:
        history, actuals = split_history(train, cutoff=cutoff)
        cpos = all_months.index(cutoff)
        tmonths = all_months[cpos + 1 : cpos + 4]
        p_lin = predict_linear(history, tmonths)
        p_bst = predict_boosting(history, tmonths)
        df = actuals.merge(p_lin, on="id").merge(p_bst, on="id")
        oof[cutoff] = df

        pred = W_LINEAR * df["pred_linear"].to_numpy() + (1.0 - W_LINEAR) * df["pred_boost"].to_numpy()
        wape = compute_wape(df["actual"].to_numpy(), pred)
        mase = float(compute_mase_per_sku(history, df[["id", "actual"]].assign(prediction=pred)).median())
        wapes.append(wape)
        mases.append(mase)
        print(f"  CV {cutoff} ({tmonths[0]}..{tmonths[-1]}): WAPE={wape:.4f} | median_MASE={mase:.4f}")

    print(f"4-season CV mean WAPE={np.mean(wapes):.4f} | mean median_MASE={np.mean(mases):.4f}")

    w_grid = np.round(np.arange(0.50, 0.81, 0.05), 2)
    loco_wapes, loco_ws = [], []
    for test_c in CUTOFFS:
        tr_cs = [c for c in CUTOFFS if c != test_c]
        best_w, best_s = None, 1e9
        for w in w_grid:
            s = np.mean([
                compute_wape(
                    oof[c]["actual"].to_numpy(),
                    w * oof[c]["pred_linear"].to_numpy() + (1.0 - w) * oof[c]["pred_boost"].to_numpy(),
                )
                for c in tr_cs
            ])
            if s < best_s:
                best_s, best_w = float(s), float(w)
        p_te = best_w * oof[test_c]["pred_linear"].to_numpy() + (1.0 - best_w) * oof[test_c]["pred_boost"].to_numpy()
        loco_wapes.append(compute_wape(oof[test_c]["actual"].to_numpy(), p_te))
        loco_ws.append(best_w)
    print(f"LOCO weights={loco_ws} | mean LOCO WAPE={np.mean(loco_wapes):.4f}")


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("Running 4-season CV & LOCO verification...")
    run_cv_and_loco(train)

    p_lin = predict_linear(train, TARGET_MONTHS)
    p_bst = predict_boosting(train, TARGET_MONTHS)

    merged = (
        sample_sub[["id"]]
        .merge(p_lin, on="id", how="left")
        .merge(p_bst, on="id", how="left")
    )

    if merged["pred_linear"].isna().any() or merged["pred_boost"].isna().any():
        raise ValueError("Missing predictions after merging with sample_submission.")

    merged["prediction"] = np.clip(
        W_LINEAR * merged["pred_linear"] + (1.0 - W_LINEAR) * merged["pred_boost"],
        a_min=0.0,
        a_max=None,
    )

    submission = merged[["id", "prediction"]]
    submission.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved submission to: {OUTPUT_PATH}")
    print(f"Shape: {submission.shape}")
    print(f"NaNs: {submission['prediction'].isna().sum()}")
    print(
        f"Min/Mean/Max: {submission['prediction'].min():.4f} / "
        f"{submission['prediction'].mean():.4f} / {submission['prediction'].max():.4f}"
    )


if __name__ == "__main__":
    main()
