"""Улучшенный ансамблевый пайплайн для прогноза спроса по SKU (метрика WAPE).

Ключевые улучшения относительно базового решения:
1. Выравнивание лосса под WAPE: таргет нормируется на масштаб SKU (mean_12),
   а модели обучаются с sample_weight = scale (и L1 / Huber лоссом).
2. Единая модель по всем 3 горизонтам (h=1, 2, 3) с точными сезонными лагами
   для целевого месяца (lag_12, lag_24, сглаженный лаг-12, сезонные индексы).
3. Обучение с c=6 (включая прошлую зиму), чтобы деревья и линейная модель
   видели зимний сезон даже при малом числе лет истории.
4. Ансамбль 4 разнообразных семейств:
   - 3x HistGradientBoostingRegressor (loss='absolute_error', разная глубина)
   - HuberRegressor (near-L1 линейная модель с OneHot(h, unit))
   - ExtraTreesRegressor (с клиппингом выбросов таргета)
   - RandomForestRegressor (с клиппингом выбросов таргета)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from evaluate_sku import _get_month_columns, compute_wape, split_history


def compute_seasonal_indices(
    vals: np.ndarray, month_nums: np.ndarray, units: np.ndarray
) -> tuple[dict[int, float], dict[str, dict[int, float]]]:
    """Вычисляет глобальные и unit-уровневые сезонные индексы по истории."""
    weights = np.maximum(vals.mean(axis=1), 0.0)
    tot_w = max(float(weights.sum()), 1.0)

    global_idx: dict[int, float] = {}
    for m in range(1, 13):
        mask_m = month_nums == m
        if mask_m.any():
            m_vals = vals[:, mask_m].mean(axis=1)
            global_idx[m] = float(m_vals.sum() / tot_w)
        else:
            global_idx[m] = 1.0

    g_mean = float(np.mean(list(global_idx.values())))
    if g_mean > 0:
        global_idx = {k: v / g_mean for k, v in global_idx.items()}

    unit_idx: dict[str, dict[int, float]] = {}
    for u in np.unique(units):
        u_mask = units == u
        u_vals = vals[u_mask]
        u_tot = float(u_vals.mean(axis=1).sum())
        u_dict: dict[int, float] = {}
        for m in range(1, 13):
            mask_m = month_nums == m
            if mask_m.any() and u_tot > 0:
                raw_u = float(u_vals[:, mask_m].mean(axis=1).sum() / u_tot)
                shrink = len(u_vals) / (len(u_vals) + 20.0)
                u_dict[m] = shrink * raw_u + (1.0 - shrink) * global_idx[m]
            else:
                u_dict[m] = global_idx[m]
        unit_idx[u] = u_dict

    return global_idx, unit_idx


def build_features(
    history: pd.DataFrame,
    cutoff_idx: int,
    unit_enc: np.ndarray,
    global_idx: dict[int, float],
    unit_idx: dict[str, dict[int, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Формирует матрицу признаков для горизонтов h=1, 2, 3 относительно cutoff_idx."""
    mcols = _get_month_columns(history)
    vals = np.clip(history[mcols[: cutoff_idx + 1]].to_numpy(dtype=float), 0.0, None)
    n_sku = vals.shape[0]
    units = history['unit'].to_numpy()

    w_len = min(12, cutoff_idx + 1)
    vals_12 = vals[:, cutoff_idx + 1 - w_len : cutoff_idx + 1]
    vals_6 = vals[:, max(0, cutoff_idx - 5) : cutoff_idx + 1]
    vals_3 = vals[:, max(0, cutoff_idx - 2) : cutoff_idx + 1]

    mean_12 = vals_12.mean(axis=1)
    scale = np.maximum(mean_12, 1.0)

    mean_6 = vals_6.mean(axis=1)
    mean_3 = vals_3.mean(axis=1)
    med_12 = np.median(vals_12, axis=1)
    med_3 = np.median(vals_3, axis=1)
    std_12 = vals_12.std(axis=1)
    zero_12 = (vals_12 == 0).mean(axis=1)

    w3 = np.array([0.2, 0.3, 0.5])[-vals_3.shape[1] :]
    w3 = w3 / w3.sum()
    ewm_3 = (vals_3 * w3).sum(axis=1)

    m_nums = np.array([int(mcols[i].split('-')[1]) for i in range(cutoff_idx + 1)])
    recent_3_idx = np.array([global_idx[m] for m in m_nums[max(0, cutoff_idx - 2) : cutoff_idx + 1]])
    deseas_3 = (vals_3 / np.maximum(recent_3_idx, 0.1)).mean(axis=1)

    recent_6_idx = np.array([global_idx[m] for m in m_nums[max(0, cutoff_idx - 5) : cutoff_idx + 1]])
    deseas_6 = (vals_6 / np.maximum(recent_6_idx, 0.1)).mean(axis=1)

    if cutoff_idx >= 14:
        ly_3 = vals[:, cutoff_idx - 14 : cutoff_idx - 11].sum(axis=1)
        yoy_3 = np.clip((vals_3.sum(axis=1) + 5.0) / (ly_3 + 5.0), 0.3, 3.0)
    else:
        yoy_3 = np.ones(n_sku)

    if cutoff_idx >= 17:
        ly_6 = vals[:, cutoff_idx - 17 : cutoff_idx - 11].sum(axis=1)
        yoy_6 = np.clip((vals_6.sum(axis=1) + 5.0) / (ly_6 + 5.0), 0.3, 3.0)
    else:
        yoy_6 = yoy_3

    lag_0 = vals[:, cutoff_idx]
    lag_1 = vals[:, cutoff_idx - 1]
    lag_2 = vals[:, cutoff_idx - 2]
    cutoff_month = int(mcols[cutoff_idx].split('-')[1])

    rows = []
    for h in [1, 2, 3]:
        target_month = ((cutoff_month - 1 + h) % 12) + 1
        g_seas = global_idx[target_month]
        u_seas = np.array([unit_idx[u][target_month] for u in units])

        idx_12 = cutoff_idx + h - 12
        if idx_12 >= 0:
            s_lag_12 = vals[:, idx_12]
            s_lag_13 = vals[:, idx_12 - 1] if idx_12 - 1 >= 0 else s_lag_12
            s_lag_11 = vals[:, idx_12 + 1] if idx_12 + 1 <= cutoff_idx else s_lag_12
            s_lag_12_avg3 = (s_lag_13 + s_lag_12 + s_lag_11) / 3.0
        else:
            s_lag_12 = deseas_6 * u_seas
            s_lag_13 = s_lag_12
            s_lag_11 = s_lag_12
            s_lag_12_avg3 = s_lag_12

        idx_24 = cutoff_idx + h - 24
        if idx_24 >= 0:
            s_lag_24 = vals[:, idx_24]
            s_lag_12_24 = 0.7 * s_lag_12 + 0.3 * s_lag_24
        else:
            s_lag_24 = s_lag_12
            s_lag_12_24 = s_lag_12

        snaive_yoy = s_lag_12 * (0.5 + 0.5 * yoy_3)
        deseas_pred_3 = deseas_3 * u_seas
        deseas_pred_6 = deseas_6 * u_seas

        x_h = np.column_stack([
            np.full(n_sku, h),
            unit_enc,
            np.full(n_sku, g_seas),
            u_seas,
            np.log1p(scale),
            lag_0 / scale,
            lag_1 / scale,
            lag_2 / scale,
            mean_3 / scale,
            mean_6 / scale,
            med_3 / scale,
            med_12 / scale,
            std_12 / scale,
            zero_12,
            ewm_3 / scale,
            s_lag_12 / scale,
            s_lag_13 / scale,
            s_lag_11 / scale,
            s_lag_12_avg3 / scale,
            s_lag_24 / scale,
            s_lag_12_24 / scale,
            snaive_yoy / scale,
            deseas_pred_3 / scale,
            deseas_pred_6 / scale,
            yoy_3,
            yoy_6,
            mean_3 / (mean_12 + 1.0),
        ])
        rows.append(x_h)

    return np.vstack(rows), np.tile(scale, 3)


def predict_ensemble(history: pd.DataFrame, target_months: list[str]) -> pd.DataFrame:
    """Обучает ансамбль (3x GBDT + Huber + ExtraTrees + RandomForest) и возвращает прогноз."""
    mcols = _get_month_columns(history)
    vals_all = np.clip(history[mcols].to_numpy(dtype=float), 0.0, None)
    m_nums_all = np.array([int(c.split('-')[1]) for c in mcols])
    units = history['unit'].to_numpy()

    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    unit_enc = encoder.fit_transform(history[['unit']]).ravel().astype(int)

    global_idx, unit_idx = compute_seasonal_indices(vals_all, m_nums_all, units)

    x_list, y_list, w_list = [], [], []
    for c in range(6, len(mcols) - 3):
        x_c, scale_c = build_features(history, c, unit_enc, global_idx, unit_idx)
        y_raw_c = np.concatenate([
            np.clip(history[mcols[c + 1]].to_numpy(dtype=float), 0.0, None),
            np.clip(history[mcols[c + 2]].to_numpy(dtype=float), 0.0, None),
            np.clip(history[mcols[c + 3]].to_numpy(dtype=float), 0.0, None),
        ])
        x_list.append(x_c)
        y_list.append(y_raw_c / scale_c)
        w_list.append(scale_c)

    x_tr = np.vstack(x_list)
    y_tr = np.concatenate(y_list)
    w_tr = np.concatenate(w_list)

    x_te, scale_te = build_features(history, len(mcols) - 1, unit_enc, global_idx, unit_idx)

    # 1. Multi-config HistGradientBoostingRegressor (L1 loss + WAPE sample_weight)
    gbdt_preds = []
    configs = [
        dict(learning_rate=0.04, max_iter=350, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=2.0, random_state=42),
        dict(learning_rate=0.04, max_iter=350, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=2.0, random_state=123),
        dict(learning_rate=0.03, max_iter=450, max_leaf_nodes=63, min_samples_leaf=60, l2_regularization=5.0, random_state=777),
    ]
    for cfg in configs:
        model = HistGradientBoostingRegressor(loss='absolute_error', categorical_features=[0, 1], **cfg)
        model.fit(x_tr, y_tr, sample_weight=w_tr)
        gbdt_preds.append(np.clip(model.predict(x_te), 0.0, None) * scale_te)
    p_gbdt = np.mean(gbdt_preds, axis=0)

    # 2. HuberRegressor (near-L1 linear model with OneHot(h, unit))
    ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')
    x_tr_cat = ohe.fit_transform(x_tr[:, :2])
    x_te_cat = ohe.transform(x_te[:, :2])

    x_tr_num = np.clip(x_tr[:, 2:], -10.0, 20.0)
    x_te_num = np.clip(x_te[:, 2:], -10.0, 20.0)
    scaler = StandardScaler()
    x_tr_num_s = scaler.fit_transform(x_tr_num)
    x_te_num_s = scaler.transform(x_te_num)

    x_tr_lin = np.hstack([x_tr_cat, x_tr_num_s])
    x_te_lin = np.hstack([x_te_cat, x_te_num_s])

    huber = HuberRegressor(epsilon=1.1, alpha=5.0, max_iter=2000)
    huber.fit(x_tr_lin, y_tr, sample_weight=w_tr / w_tr.mean())
    p_huber = np.clip(huber.predict(x_te_lin), 0.0, None) * scale_te

    # 3. ExtraTreesRegressor + RandomForestRegressor (clipped target ratio for MSE robustness)
    y_tr_clip = np.clip(y_tr, 0.0, 8.0)
    et = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=30, max_features=0.7, n_jobs=-1, random_state=42)
    et.fit(x_tr, y_tr_clip, sample_weight=w_tr)
    p_et = np.clip(et.predict(x_te), 0.0, None) * scale_te

    rf = RandomForestRegressor(n_estimators=80, min_samples_leaf=30, max_features=0.6, n_jobs=-1, random_state=42)
    rf.fit(x_tr, y_tr_clip, sample_weight=w_tr)
    p_rf = np.clip(rf.predict(x_te), 0.0, None) * scale_te

    p_ens = np.clip(0.40 * p_gbdt + 0.40 * p_huber + 0.10 * p_et + 0.10 * p_rf, 0.0, None)

    n_sku = len(history)
    dfs = []
    for h_idx, tm in enumerate(target_months):
        dfs.append(
            pd.DataFrame({
                'id': history['sku'].astype(str) + '_' + tm,
                'prediction': p_ens[h_idx * n_sku : (h_idx + 1) * n_sku],
            })
        )
    return pd.concat(dfs, ignore_index=True)


def run_cv(train: pd.DataFrame) -> None:
    """Запускает кросс-валидацию на 4 сезонных срезах."""
    mcols = _get_month_columns(train)
    cutoffs = ['2020-11', '2021-02', '2021-05', '2021-08']
    wapes = []
    for cutoff in cutoffs:
        hist, actuals = split_history(train, cutoff)
        idx = mcols.index(cutoff)
        tms = mcols[idx + 1 : idx + 4]
        preds = predict_ensemble(hist, tms)
        merged = actuals.merge(preds, on='id')
        w = compute_wape(merged['actual'].to_numpy(dtype=float), merged['prediction'].to_numpy(dtype=float))
        wapes.append(w)
        print(f'CV cutoff={cutoff} ({tms}): WAPE = {w:.5f}')
    print(f'MEAN CV WAPE (4 cutoffs): {np.mean(wapes):.5f}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Генерация улучшенного ансамблевого сабмишена (WAPE-aligned).')
    parser.add_argument('--train', type=Path, default=Path('data/train.csv'))
    parser.add_argument('--sample', type=Path, default=Path('data/sample_submission.csv'))
    parser.add_argument('--output', type=Path, default=Path('submission_v2.csv'))
    parser.add_argument('--cv', action='store_true', help='Также прогнать 4-срезовую CV перед генерацией сабмишена.')
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    sample_sub = pd.read_csv(args.sample)

    if args.cv:
        run_cv(train)

    target_months = ['2021-12', '2022-01', '2022-02']
    preds = predict_ensemble(train, target_months)
    out = sample_sub[['id']].merge(preds, on='id', how='left')

    assert len(out) == len(sample_sub)
    assert np.isfinite(out['prediction'].to_numpy(dtype=float)).all()

    out.to_csv(args.output, index=False)
    print(f'Saved: {args.output} (rows={len(out)})')
    print(
        f"Min: {out['prediction'].min():.4f}, Median: {out['prediction'].median():.4f}, "
        f"Mean: {out['prediction'].mean():.4f}, Max: {out['prediction'].max():.4f}, "
        f"Sum: {out['prediction'].sum():.2f}"
    )


if __name__ == '__main__':
    main()
