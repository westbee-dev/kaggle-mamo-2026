"""Генерация итогового файла предсказаний submission.csv (копия стратегии из notebooks/05_ensembles.ipynb).

Итоговый ансамбль (блендинг):
    0.55 * HuberRegressor (04_linear_final.ipynb: 8 признаков, ШТ / НЕ ШТ, Фурье с 1 гармоникой)
  + 0.45 * bagged HistGradientBoostingRegressor (03_boosting_models.ipynb: 5 конфигураций,
           loss='absolute_error', 16 признаков, min_samples_leaf=10, обучение со среза i = 11)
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


# Пути и ключевые параметры эксперимента
DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_PATH = Path(__file__).resolve().parent / "submission.csv"
TARGET_MONTHS = ["2021-12", "2022-01", "2022-02"]
CUTOFFS = ["2020-11", "2021-02", "2021-05", "2021-08"]

# 16 признаков для ветки градиентного бустинга (feature_cols_v2 из 03_boosting_models.ipynb)
FEATURE_COLS_BOOST = [
    "unit_encoded", "lag_1", "lag_2", "lag_3", "lag_6",
    "lag_10", "lag_11", "lag_12",
    "rolling_mean_3", "rolling_mean_12",
    "roll_med_3", "roll_med_12", "roll_std_12",
    "zero_share_12", "trend_3_12", "cutoff_month",
]

# 5 конфигураций HistGradientBoostingRegressor для бэггинга (снижение разброса предсказаний)
HGB_CONFIGS = [
    dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=31, min_samples_leaf=10, l2_regularization=1.0, random_state=1),
    dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=2.0, random_state=42),
    dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=63, min_samples_leaf=10, l2_regularization=1.0, random_state=123),
    dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=23, min_samples_leaf=10, l2_regularization=1.5, random_state=7),
    dict(learning_rate=0.03, max_iter=300, max_leaf_nodes=45, min_samples_leaf=10, l2_regularization=0.5, random_state=99),
]


# === 1. Линейная модель (HuberRegressor из 04_linear_final.ipynb) ===


def make_fourier_features(month_nums: np.ndarray, n_harmonics: int = 2) -> np.ndarray:
    """Строит матрицу синусов и косинусов номера месяца (период 12 месяцев)."""
    cols = []
    for k in range(1, n_harmonics + 1):
        cols.append(np.sin(2 * np.pi * k * month_nums / 12))
        cols.append(np.cos(2 * np.pi * k * month_nums / 12))
    return np.column_stack(cols)


def get_fourier_curve(history: pd.DataFrame, n_harmonics: int = 1) -> tuple[dict[int, float], float]:
    """Подгоняет гладкую сезонную кривую Фурье по суммарным продажам всей сети за прошлые месяцы."""
    hist_months = _get_month_columns(history)
    # Суммируем продажи по всем SKU в каждом месяце истории
    y = history[hist_months].sum().to_numpy(dtype=float)
    m_nums = np.array([int(col.split("-")[1]) for col in hist_months])

    reg = LinearRegression()
    reg.fit(make_fourier_features(m_nums, n_harmonics), y)

    # Получаем ожидаемый уровень продаж для каждого календарного месяца (1..12)
    curve = {
        m: max(float(reg.predict(make_fourier_features(np.array([m]), n_harmonics))[0]), 1.0)
        for m in range(1, 13)
    }
    avg_curve = float(np.mean(list(curve.values())))
    return curve, avg_curve


def make_linear_features(
    history: pd.DataFrame, c: int, curve: dict[int, float], avg_curve: float
) -> pd.DataFrame:
    """Собирает 8 признаков для каждого SKU на момент отсечки c (прогноз суммы за 3 следующих месяца)."""
    month_cols = _get_month_columns(history)
    m_num = int(month_cols[c].split("-")[1])

    # Номера следующих 3 месяцев и сезонный мультипликатор по кривой Фурье
    next_3_m = [((m_num + k - 1) % 12) + 1 for k in [1, 2, 3]]
    mult_3m = sum(curve[m] for m in next_3_m) / (3 * avg_curve)

    # Окно последних 12 месяцев до отсечки c включительно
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


def build_train_stack(
    history: pd.DataFrame, curve: dict[int, float], avg_curve: float
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Нарезает историю на все доступные 3-месячные окна (начиная с c = 11) и склеивает их в один датасет."""
    hist_months = _get_month_columns(history)
    X_list, y_list, mask_list = [], [], []
    sht_mask = (history["unit"] == "ШТ").to_numpy()

    for c in range(11, len(hist_months) - 3):
        X_list.append(make_linear_features(history, c, curve, avg_curve))
        # Таргет — суммарные продажи SKU за 3 месяца после отсечки c
        y_list.append(history[hist_months[c + 1 : c + 4]].sum(axis=1))
        mask_list.append(sht_mask)

    return (
        pd.concat(X_list, ignore_index=True),
        pd.concat(y_list, ignore_index=True),
        np.concatenate(mask_list),
    )


def predict_linear(history: pd.DataFrame, target_months: list[str]) -> pd.DataFrame:
    """Обучает две модели HuberRegressor (для ШТ и НЕ ШТ) и раскладывает 3-месячный прогноз по Фурье."""
    hist_months = _get_month_columns(history)
    curve, avg_curve = get_fourier_curve(history, n_harmonics=1)
    X_tr, y_tr, m_tr = build_train_stack(history, curve, avg_curve)

    # Раздельное обучение: штучные товары (ШТ) и остальные единицы измерения имеют разный масштаб
    pipe_sht = Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=1000))])
    pipe_other = Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=1000))])
    pipe_sht.fit(X_tr[m_tr], y_tr[m_tr])
    pipe_other.fit(X_tr[~m_tr], y_tr[~m_tr])

    # Прогноз суммы за 3 целевых месяца от самого свежего месяца в history
    X_te = make_linear_features(history, len(hist_months) - 1, curve, avg_curve)
    sht_mask = (history["unit"] == "ШТ").to_numpy()
    pred_3m = np.zeros(len(history))
    pred_3m[sht_mask] = np.clip(pipe_sht.predict(X_te[sht_mask]), 0, None)
    pred_3m[~sht_mask] = np.clip(pipe_other.predict(X_te[~sht_mask]), 0, None)

    # Раскладываем прогнозную 3-месячную сумму на 3 отдельных месяца пропорционально кривой Фурье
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


# === 2. Градиентный бустинг (HistGradientBoostingRegressor из 03_boosting_models.ipynb) ===


def extract_boost_features(history: pd.DataFrame, encoder: OrdinalEncoder) -> pd.DataFrame:
    """Извлекает 16 табличных признаков для каждого SKU по последнему месяцу переданной истории."""
    month_cols = _get_month_columns(history)
    features = pd.DataFrame(index=history.index)
    features["sku"] = history["sku"]
    features["unit_encoded"] = encoder.transform(history[["unit"]]).ravel().astype(int)

    # Лаги продаж (недавние, полугодовой и прошлогодний квартал)
    features["lag_1"] = history[month_cols[-1]]
    features["lag_2"] = history[month_cols[-2]]
    features["lag_3"] = history[month_cols[-3]]
    features["lag_6"] = history[month_cols[-6]]
    features["lag_10"] = history[month_cols[-10]]
    features["lag_11"] = history[month_cols[-11]]
    features["lag_12"] = history[month_cols[-12]]

    # Скользящие статистики за 3 и 12 месяцев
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
    """Обучает бэггинг из 5 моделей HistGradientBoostingRegressor (MAE) на всех сезонных срезах с i = 11."""
    hist_months = _get_month_columns(history)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(history[["unit"]])

    # Собираем обучающую стопку по всем историческим срезам начиная с i = 11 (декабрь 2019)
    train_X_list, train_y_list = [], []
    for i in range(11, len(hist_months) - 3):
        hist_slice = history.drop(columns=hist_months[i + 1 :])
        train_X_list.append(extract_boost_features(hist_slice, encoder)[FEATURE_COLS_BOOST].values)
        train_y_list.append(history[hist_months[i + 1 : i + 4]].values)

    X_train_pool = np.vstack(train_X_list)
    y_train_pool = np.vstack(train_y_list)
    X_val_pool = extract_boost_features(history, encoder)[FEATURE_COLS_BOOST].values

    # Усредняем предсказания 5 разных конфигураций бустинга с loss='absolute_error'
    preds = []
    for cfg in HGB_CONFIGS:
        model = MultiOutputRegressor(
            HistGradientBoostingRegressor(loss="absolute_error", **cfg),
            n_jobs=-1,
        )
        model.fit(X_train_pool, y_train_pool)
        preds.append(np.clip(model.predict(X_val_pool), a_min=0.0, a_max=None))
    y_pred = np.mean(preds, axis=0)

    # Переводим матрицу (n_sku, 3) в длинный формат id -> pred_boost
    preds_wide = pd.DataFrame(y_pred, columns=target_months)
    preds_wide["sku"] = history["sku"]
    preds_melted = preds_wide.melt(
        id_vars="sku", value_vars=target_months, var_name="month", value_name="pred_boost"
    )
    preds_melted["id"] = preds_melted["sku"].astype(str) + "_" + preds_melted["month"]
    return preds_melted[["id", "pred_boost"]]


# === 3. Валидация по 4 сезонам, подбор веса w и проверка устойчивости (LOCO) ===


def run_cv_and_loco(train: pd.DataFrame) -> float:
    """Повторяет шаги 2–4 из 05_ensembles.ipynb: OOF на 4 отсечках, перебор веса w и LOCO-проверка."""
    all_months = _get_month_columns(train)
    oof_data = {}
    solo_rows = []

    # Шаг 2: собираем честные проверочные прогнозы (OOF) на 4 сезонных отсечках
    for cutoff in CUTOFFS:
        history, actuals = split_history(train, cutoff=cutoff)
        cutoff_pos = all_months.index(cutoff)
        target_months = all_months[cutoff_pos + 1 : cutoff_pos + 4]
        period_label = f"{target_months[0]} — {target_months[-1]}"

        p_lin = predict_linear(history, target_months)
        p_bst = predict_boosting(history, target_months)

        # Объединяем прогнозы двух моделей строго по id
        df = actuals.merge(p_lin, on="id").merge(p_bst, on="id")
        oof_data[cutoff] = (history, df, period_label)

        wape_lin = compute_wape(df["actual"].to_numpy(), df["pred_linear"].to_numpy())
        wape_bst = compute_wape(df["actual"].to_numpy(), df["pred_boost"].to_numpy())

        err_lin = df["pred_linear"] - df["actual"]
        err_bst = df["pred_boost"] - df["actual"]
        err_corr = float(np.corrcoef(err_lin, err_bst)[0, 1])

        solo_rows.append({
            "Отсечка": cutoff,
            "Период": period_label,
            "WAPE Huber": round(wape_lin, 4),
            "WAPE Boosting": round(wape_bst, 4),
            "Корреляция ошибок": round(err_corr, 4),
        })

    solo_df = pd.DataFrame(solo_rows)
    print("\n--- Шаг 2. OOF-проверка одиночных моделей по 4 отсечкам ---")
    print(solo_df.to_string(index=False))
    print(f"Средний WAPE HuberRegressor: {solo_df['WAPE Huber'].mean():.4f}")
    print(f"Средний WAPE Boosting:       {solo_df['WAPE Boosting'].mean():.4f}")

    # Шаг 3: перебор веса w от 0.00 до 1.00 с шагом 0.05
    weights_grid = np.round(np.linspace(0.0, 1.0, 21), 2)
    grid_rows = []
    for w in weights_grid:
        wapes_w, mases_w = [], []
        for cutoff in CUTOFFS:
            history, df, _ = oof_data[cutoff]
            pred = w * df["pred_linear"].to_numpy() + (1.0 - w) * df["pred_boost"].to_numpy()
            wapes_w.append(compute_wape(df["actual"].to_numpy(), pred))
            ev = df[["id", "actual"]].assign(prediction=pred)
            mases_w.append(float(compute_mase_per_sku(history, ev).median()))
        grid_rows.append({
            "w": float(w),
            "mean_wape": float(np.mean(wapes_w)),
            "mean_mase": float(np.mean(mases_w)),
        })

    grid_df = pd.DataFrame(grid_rows)
    best_row = grid_df.loc[grid_df["mean_wape"].idxmin()]
    best_w = float(best_row["w"])
    print("\n--- Шаг 3. Подбор веса ансамбля w (0.00..1.00) ---")
    print(
        f"Лучший вес: w = {best_w:.2f} -> "
        f"mean_WAPE = {best_row['mean_wape']:.4f}, mean_MASE = {best_row['mean_mase']:.4f}"
    )

    # Шаг 4: проверка устойчивости веса через отложенный сезон (LOCO)
    loco_wapes, loco_weights = [], []
    for test_cutoff in CUTOFFS:
        train_cutoffs = [c for c in CUTOFFS if c != test_cutoff]
        best_w_train, best_score_train = None, 1e9
        for w in weights_grid:
            scores = []
            for c in train_cutoffs:
                _, df, _ = oof_data[c]
                pred = w * df["pred_linear"].to_numpy() + (1.0 - w) * df["pred_boost"].to_numpy()
                scores.append(compute_wape(df["actual"].to_numpy(), pred))
            if np.mean(scores) < best_score_train:
                best_score_train = float(np.mean(scores))
                best_w_train = float(w)
        _, df_test, _ = oof_data[test_cutoff]
        pred_test = best_w_train * df_test["pred_linear"].to_numpy() + (1.0 - best_w_train) * df_test["pred_boost"].to_numpy()
        loco_wapes.append(compute_wape(df_test["actual"].to_numpy(), pred_test))
        loco_weights.append(best_w_train)

    print("\n--- Шаг 4. Проверка устойчивости (LOCO) и итоговая сводка ---")
    print(f"LOCO веса: {loco_weights} | средний LOCO WAPE: {np.mean(loco_wapes):.4f}")

    final_rows = []
    for cutoff in CUTOFFS:
        history, df, period_label = oof_data[cutoff]
        actual = df["actual"].to_numpy()
        p_lin = df["pred_linear"].to_numpy()
        p_bst = df["pred_boost"].to_numpy()
        p_ens = best_w * p_lin + (1.0 - best_w) * p_bst

        variants = [
            ("HuberRegressor (соло)", p_lin),
            ("HistGradientBoosting (соло)", p_bst),
            (f"Ансамбль (w={best_w:.2f})", p_ens),
        ]
        for name, pred in variants:
            wape = compute_wape(actual, pred)
            ev = df[["id", "actual"]].assign(prediction=pred)
            mase = compute_mase_per_sku(history, ev)
            final_rows.append({
                "Модель": name,
                "Период": period_label,
                "WAPE": float(wape),
                "Медиана MASE": float(mase.median()),
                "Доля MASE < 1": float((mase < 1).mean()),
            })

    final_by_period = pd.DataFrame(final_rows)
    final_summary = (
        final_by_period
        .groupby("Модель", sort=False)[["WAPE", "Медиана MASE", "Доля MASE < 1"]]
        .mean()
    )
    final_summary["WAPE"] = final_summary["WAPE"].round(4)
    final_summary["Медиана MASE"] = final_summary["Медиана MASE"].round(4)
    final_summary["Доля MASE < 1"] = final_summary["Доля MASE < 1"].map(lambda x: f"{x:.1%}")
    print("\nИтоговая сводка (среднее по 4 сезонам):")
    print(final_summary.to_string())

    return best_w


# === 5. Генерация итогового submission.csv на всей истории до 2021-11 ===


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("Запуск 4-сезонной кросс-валидации и LOCO-проверки...")
    best_w = run_cv_and_loco(train)

    p_lin = predict_linear(train, TARGET_MONTHS)
    p_bst = predict_boosting(train, TARGET_MONTHS)

    merged = (
        sample_sub[["id"]]
        .merge(p_lin, on="id", how="left")
        .merge(p_bst, on="id", how="left")
    )

    if merged["pred_linear"].isna().any() or merged["pred_boost"].isna().any():
        raise ValueError("Обнаружены пропуски после объединения предсказаний с sample_submission.")

    merged["prediction"] = np.clip(
        best_w * merged["pred_linear"] + (1.0 - best_w) * merged["pred_boost"],
        a_min=0.0,
        a_max=None,
    )

    submission = merged[["id", "prediction"]]
    submission.to_csv(OUTPUT_PATH, index=False)

    print(f"\nФайл посылки сохранён: {OUTPUT_PATH}")
    print(f"Размер: {submission.shape} | Пропуски: {submission['prediction'].isna().sum()}")
    print(
        f"Мин / Среднее / Макс: {submission['prediction'].min():.4f} / "
        f"{submission['prediction'].mean():.4f} / {submission['prediction'].max():.4f}"
    )


if __name__ == "__main__":
    main()
