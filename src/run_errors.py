import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data import (
    load_sales,
    load_store,
    prepare_windows,
)
from src.evaluate import bootstrap_delta_rmspe, metrics
from src.train import fit_catboost, predict


HISTORICAL_SALES_FEATURES = [
    "store_median",
    "weekday_median",
    "recent_mean",
    "last_year",
    "promo_median",
    "sales_28_days_before_cutoff",
    "recent_std",
    "recent_weekday_median",
    "recent_mean_promo",
    "recent_mean_no_promo",
    "store_median_promo",
    "store_median_no_promo",
]

WINDOW_LABELS = {
    "window_1": "Окно 1 (03.01-13.02)",
    "window_2": "Окно 2 (28.03-08.05)",
    "window_3": "Окно 3 (20.06-31.07)",
}


def _compute_closure_context(val_df: pd.DataFrame, sales_before_cutoff: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free flags for days adjacent to store closures using Open schedule."""
    last_day_open = (
        sales_before_cutoff.sort_values("Date")
        .groupby("Store")["Open"]
        .last()
        .to_dict()
    )
    df = val_df.sort_values(["Store", "Date"]).copy()
    prev_open = df.groupby("Store")["Open"].shift(1)
    first_mask = prev_open.isna()
    df.loc[first_mask, "_prev_open"] = df.loc[first_mask, "Store"].map(last_day_open).fillna(1)
    df.loc[~first_mask, "_prev_open"] = prev_open.loc[~first_mask]
    df["_next_open"] = df.groupby("Store")["Open"].shift(-1).fillna(1)

    df["is_day_after_closure"] = ((df["Open"] == 1) & (df["_prev_open"] == 0)).astype(int)
    df["is_day_before_closure"] = ((df["Open"] == 1) & (df["_next_open"] == 0)).astype(int)
    return df.drop(columns=["_prev_open", "_next_open"])


def _summarize_group(sub: pd.DataFrame, pred_col: str = "Prediction") -> Dict[str, Any]:
    scored = sub.loc[sub["Sales"] > 0]
    if scored.empty:
        return {
            "stores": 0,
            "rows": 0,
            "rmspe": None,
            "mae": None,
            "bias": None,
            "median_abs_rel_err": None,
            "p90_abs_rel_err": None,
            "share_err_gt_30pct": None,
            "small_group": True,
        }
    m = metrics(scored, scored[pred_col].to_numpy())
    actual = scored["Sales"].to_numpy()
    pred = scored[pred_col].to_numpy()
    abs_rel_err = np.abs((pred - actual) / actual)
    stores = int(scored["Store"].nunique())
    rows = int(m["rows"])
    return {
        "stores": stores,
        "rows": rows,
        "rmspe": m["rmspe"],
        "mae": m["mae"],
        "bias": m["bias"],
        "median_abs_rel_err": float(np.median(abs_rel_err)),
        "p90_abs_rel_err": float(np.quantile(abs_rel_err, 0.90)),
        "share_err_gt_30pct": float(np.mean(abs_rel_err > 0.30)),
        "small_group": bool(stores < 50 or rows < 500),
    }


def compute_slice_table(df: pd.DataFrame, groups: List[Tuple[str, pd.Series]]) -> List[Dict[str, Any]]:
    rows = []
    for label, mask in groups:
        sub = df.loc[mask]
        stats = _summarize_group(sub)
        stats["group"] = label
        rows.append(stats)
    return rows


def build_all_slices(pooled_df: pd.DataFrame) -> Dict[str, Any]:
    scored = pooled_df.loc[pooled_df["Sales"] > 0].copy()

    # 0. By validation window (3 equal windows)
    window_slice = compute_slice_table(
        scored,
        [(WINDOW_LABELS[w], scored["window_name"] == w) for w in ["window_1", "window_2", "window_3"]],
    )

    # 1. Forecast horizon (weeks 1..6 across all 3 windows)
    horizon_groups = [
        (f"Неделя {w} (дни {(w - 1) * 7 + 1}-{w * 7})", scored["horizon_week"] == w)
        for w in range(1, 7)
    ]
    horizon_slice = compute_slice_table(scored, horizon_groups)

    # 2. Day of week (1=Mon .. 7=Sun) across all 3 windows
    dow_names = {1: "1 (Пн)", 2: "2 (Вт)", 3: "3 (Ср)", 4: "4 (Чт)", 5: "5 (Пт)", 6: "6 (Сб)", 7: "7 (Вс)"}
    dow_slice = compute_slice_table(
        scored, [(dow_names[d], scored["DayOfWeek"] == d) for d in range(1, 8)]
    )

    # 3. Closure and holiday context across all 3 windows
    is_state_hol = scored["StateHoliday"].astype(str) != "0"
    after_cl = (scored["is_day_after_closure"] == 1) & (~is_state_hol)
    before_cl = (scored["is_day_before_closure"] == 1) & (~is_state_hol) & (~after_cl)
    regular = (~is_state_hol) & (~after_cl) & (~before_cl)
    closure_slice = compute_slice_table(
        scored,
        [
            ("Обычный рабочий день", regular),
            ("День перед закрытием (Open=0 завтра)", before_cl),
            ("День после закрытия (Open=0 вчера)", after_cl),
            ("Гос. праздник (StateHoliday != 0)", is_state_hol),
        ],
    )

    # 4. 2014 H2 gap / last_year_available (pooled 3 windows, July 2015, and June vs July cohort control in W3)
    last_year_pooled = compute_slice_table(
        scored,
        [
            ("3 окна: last_year есть", scored["last_year_available"].astype(bool)),
            ("3 окна: last_year отсутствует (gap 2014)", ~scored["last_year_available"].astype(bool)),
        ],
    )
    july_scored = scored.loc[scored["Date"] >= pd.Timestamp("2015-07-01")]
    last_year_july = compute_slice_table(
        july_scored,
        [
            ("Июль 2015: last_year есть", july_scored["last_year_available"].astype(bool)),
            ("Июль 2015: last_year отсутствует (180 маг.)", ~july_scored["last_year_available"].astype(bool)),
        ],
    )

    w3_scored = scored.loc[scored["window_name"] == "window_3"]
    gap_stores = set(w3_scored.loc[~w3_scored["last_year_available"].astype(bool), "Store"].unique())
    june_mask = w3_scored["Date"] < pd.Timestamp("2015-07-01")
    july_w3_mask = w3_scored["Date"] >= pd.Timestamp("2015-07-01")
    cohort_confounding_w3 = compute_slice_table(
        w3_scored,
        [
            ("Июнь 20-30 (лаги есть): 935 регулярных", june_mask & (~w3_scored["Store"].isin(gap_stores))),
            ("Июнь 20-30 (лаги есть): 180 маг. когорты gap", june_mask & w3_scored["Store"].isin(gap_stores)),
            ("Июль 1-31 (лаги есть): 935 регулярных", july_w3_mask & (~w3_scored["Store"].isin(gap_stores))),
            ("Июль 1-31 (лагов нет): 180 маг. когорты gap", july_w3_mask & w3_scored["Store"].isin(gap_stores)),
        ],
    )

    w2_scored = scored.loc[scored["window_name"] == "window_2"]
    w2_zero_last_year = compute_slice_table(
        w2_scored,
        [
            ("Окно 2: last_year > 0 (обычный лаг)", w2_scored["last_year"] > 0),
            ("Окно 2: last_year == 0 (закрыт 364 дня назад)", w2_scored["last_year"] == 0),
        ],
    )

    # 5. StoreType and Assortment across all 3 windows
    st_groups = [(f"StoreType = {st}", scored["StoreType"] == st) for st in sorted(scored["StoreType"].unique())]
    store_type_slice = compute_slice_table(scored, st_groups)

    assort_groups = [(f"Assortment = {a}", scored["Assortment"] == a) for a in sorted(scored["Assortment"].unique())]
    assortment_slice = compute_slice_table(scored, assort_groups)

    # 6. Pre-prediction store scale slice (store_median) vs post-hoc actual Sales slice
    sm_q10 = float(scored["store_median"].quantile(0.10))
    sm_q90 = float(scored["store_median"].quantile(0.90))
    store_scale_pre_pred = compute_slice_table(
        scored,
        [
            (f"Малый масштаб (store_median <= {sm_q10:.0f}, 10%)", scored["store_median"] <= sm_q10),
            (f"Средний масштаб ({sm_q10:.0f}..{sm_q90:.0f}, 80%)", (scored["store_median"] > sm_q10) & (scored["store_median"] < sm_q90)),
            (f"Крупный масштаб (store_median >= {sm_q90:.0f}, 10%)", scored["store_median"] >= sm_q90),
        ],
    )

    q10 = float(scored["Sales"].quantile(0.10))
    q90 = float(scored["Sales"].quantile(0.90))
    sales_level_slice = compute_slice_table(
        scored,
        [
            (f"Низкие продажи (<= {q10:.0f}, нижние 10%)", scored["Sales"] <= q10),
            (f"Средние продажи ({q10:.0f}..{q90:.0f}, 80%)", (scored["Sales"] > q10) & (scored["Sales"] < q90)),
            (f"Высокие продажи (>= {q90:.0f}, верхние 10%)", scored["Sales"] >= q90),
        ],
    )

    # 7. Store-level distribution across all 3 windows (1115 stores)
    store_rows = []
    for store_id, grp in scored.groupby("Store"):
        rel = (grp["Prediction"] - grp["Sales"]) / grp["Sales"]
        abs_rel = np.abs(rel)
        bias_val = float(np.mean(rel))
        store_rows.append({
            "Store": int(store_id),
            "StoreType": str(grp["StoreType"].iloc[0]),
            "Assortment": str(grp["Assortment"].iloc[0]),
            "last_year_available_share": float(grp["last_year_available"].mean()),
            "rows": int(len(grp)),
            "mean_sales": float(grp["Sales"].mean()),
            "mean_pred": float(grp["Prediction"].mean()),
            "rmspe": float(np.sqrt(np.mean(rel ** 2))),
            "mae": float(np.mean(np.abs(grp["Prediction"] - grp["Sales"]))),
            "bias": bias_val,
            "abs_bias": abs(bias_val),
            "median_abs_rel_err": float(np.median(abs_rel)),
        })
    store_stats_df = pd.DataFrame(store_rows).sort_values("rmspe", ascending=False).reset_index(drop=True)
    persistent_df = store_stats_df.loc[
        (store_stats_df["abs_bias"] > 0.15) & (store_stats_df["median_abs_rel_err"] > 0.14)
    ].sort_values("abs_bias", ascending=False)

    return {
        "by_window_3w": window_slice,
        "horizon_3w": horizon_slice,
        "day_of_week_3w": dow_slice,
        "closure_holiday_3w": closure_slice,
        "closure_sandwich_rows": int(((scored["is_day_before_closure"] == 1) & (scored["is_day_after_closure"] == 1)).sum()),
        "last_year_pooled_3w": last_year_pooled,
        "last_year_july_w3": last_year_july,
        "cohort_confounding_w3": cohort_confounding_w3,
        "w2_zero_last_year": w2_zero_last_year,
        "store_type_3w": store_type_slice,
        "assortment_3w": assortment_slice,
        "store_scale_pre_pred_3w": store_scale_pre_pred,
        "sales_level_3w": sales_level_slice,
        "store_level_summary": {
            "total_stores": int(len(store_stats_df)),
            "median_store_rmspe": float(store_stats_df["rmspe"].median()),
            "p90_store_rmspe": float(store_stats_df["rmspe"].quantile(0.90)),
            "p95_store_rmspe": float(store_stats_df["rmspe"].quantile(0.95)),
            "stores_rmspe_gt_25pct": int((store_stats_df["rmspe"] > 0.25).sum()),
            "stores_rmspe_gt_30pct": int((store_stats_df["rmspe"] > 0.30).sum()),
            "persistent_shift_stores_count": int(len(persistent_df)),
            "top15_worst_stores": store_stats_df.head(15).to_dict(orient="records"),
            "top15_persistent_shift_stores": persistent_df.head(15).to_dict(orient="records"),
        },
        "store_stats_df": store_stats_df,
    }


def extract_failure_modes(
    pooled_df: pd.DataFrame,
    store_stats_df: pd.DataFrame,
    sales_all: pd.DataFrame,
    store_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Identify concrete real examples and statistics for main failure modes across all 3 windows."""
    scored = pooled_df.loc[pooled_df["Sales"] > 0].copy()
    scored["err"] = scored["Prediction"] - scored["Sales"]
    scored["rel_err"] = scored["err"] / scored["Sales"]
    scored["abs_rel_err"] = scored["rel_err"].abs()
    scored["sq_rel_err"] = scored["rel_err"] ** 2
    total_sq_err = float(scored["sq_rel_err"].sum())

    q10 = float(scored["Sales"].quantile(0.10))

    def pack_row(r: pd.Series) -> Dict[str, Any]:
        win_cutoff = pd.Timestamp(r["window_cutoff"])
        st_hist = sales_all.loc[
            (sales_all["Store"] == r["Store"])
            & (sales_all["Date"] < win_cutoff)
            & (sales_all["Sales"] > 0)
        ]
        recent_28 = st_hist.loc[st_hist["Date"] >= (win_cutoff - pd.Timedelta(days=28))]
        return {
            "window": str(r["window_name"]),
            "window_label": WINDOW_LABELS[str(r["window_name"])],
            "Store": int(r["Store"]),
            "Date": str(pd.Timestamp(r["Date"]).date()),
            "DayOfWeek": int(r["DayOfWeek"]),
            "Promo": int(r["Promo"]),
            "StateHoliday": str(r["StateHoliday"]),
            "StoreType": str(r["StoreType"]),
            "Assortment": str(r["Assortment"]),
            "Sales": int(r["Sales"]),
            "Prediction": round(float(r["Prediction"]), 1),
            "rel_error_pct": round(float(r["rel_err"] * 100), 2),
            "abs_error": round(float(abs(r["err"])), 1),
            "weekday_median": round(float(r["weekday_median"]), 1),
            "recent_mean": round(float(r["recent_mean"]), 1),
            "recent_mean_promo": round(float(r["recent_mean_promo"]), 1),
            "recent_mean_no_promo": round(float(r["recent_mean_no_promo"]), 1),
            "last_year": round(float(r["last_year"]), 1),
            "last_year_available": bool(r["last_year_available"]),
            "is_day_before_closure": int(r["is_day_before_closure"]),
            "is_day_after_closure": int(r["is_day_after_closure"]),
            "horizon_week": int(r["horizon_week"]),
            "store_hist_min_sales": int(st_hist["Sales"].min()) if not st_hist.empty else None,
            "store_hist_max_sales": int(st_hist["Sales"].max()) if not st_hist.empty else None,
            "store_recent28_min": int(recent_28["Sales"].min()) if not recent_28.empty else None,
            "store_recent28_max": int(recent_28["Sales"].max()) if not recent_28.empty else None,
        }

    # Mode 1: Low-sales days with strong overprediction (Sales <= q10 and rel_err > +30%)
    m1_mask = (scored["Sales"] <= q10) & (scored["rel_err"] > 0.30)
    m1_df = scored.loc[m1_mask].sort_values("rel_err", ascending=False)

    # Mode 2: Sharp unexpected demand spikes (underprediction rel_err < -30%)
    m2_mask = scored["rel_err"] < -0.30
    m2_df = scored.loc[m2_mask].sort_values("rel_err", ascending=True)

    # Mode 3: Closure / holiday boundary errors (before/after closure or StateHoliday != '0', |rel_err| > 30%)
    m3_mask = (
        ((scored["is_day_before_closure"] == 1) | (scored["is_day_after_closure"] == 1) | (scored["StateHoliday"].astype(str) != "0"))
        & (scored["abs_rel_err"] > 0.30)
    )
    m3_df = scored.loc[m3_mask].sort_values("abs_rel_err", ascending=False)

    # Mode 4: Missing 2014 H2 history (last_year_available == False) with large error (|rel_err| > 25%)
    m4_mask = (~scored["last_year_available"].astype(bool)) & (scored["abs_rel_err"] > 0.25)
    m4_df = scored.loc[m4_mask].sort_values("abs_rel_err", ascending=False)

    # Mode 5: Persistent store-level drift across 3 windows (|bias| > 15% AND median |rel_err| > 14%)
    shift_stores_df = store_stats_df.loc[
        (store_stats_df["abs_bias"] > 0.15) & (store_stats_df["median_abs_rel_err"] > 0.14)
    ].sort_values("abs_bias", ascending=False)
    bad_stores = shift_stores_df["Store"].tolist()
    m5_mask = scored["Store"].isin(bad_stores)

    # Representative typical non-carnival / non-boundary examples for Mode 5 (near store 3W bias)
    mode5_examples = []
    for _, st_row in shift_stores_df.head(8).iterrows():
        st_id = int(st_row["Store"])
        st_rows = scored.loc[scored["Store"] == st_id].copy()
        clean_rows = st_rows.loc[
            (st_rows["is_day_before_closure"] == 0)
            & (st_rows["is_day_after_closure"] == 0)
            & (st_rows["StateHoliday"].astype(str) == "0")
            & (st_rows["Date"] != pd.Timestamp("2015-02-12"))
        ].copy()
        cand_df = clean_rows if not clean_rows.empty else st_rows
        cand_df["dist_to_bias"] = (cand_df["rel_err"] - float(st_row["bias"])).abs()
        rep_row = cand_df.sort_values("dist_to_bias").iloc[0]
        packed = pack_row(rep_row)
        packed["store_3w_bias_pct"] = round(float(st_row["bias"] * 100), 2)
        packed["store_3w_median_abs_rel_err_pct"] = round(float(st_row["median_abs_rel_err"] * 100), 2)
        packed["store_3w_rmspe_pct"] = round(float(st_row["rmspe"] * 100), 2)
        mode5_examples.append(packed)

    # Deduplicated union and overlap breakdown
    union_mask = m1_mask | m2_mask | m3_mask | m4_mask | m5_mask
    top_outlier_idx = scored["sq_rel_err"].idxmax()
    top_outlier_row = scored.loc[top_outlier_idx]

    # Reproducible case-study numbers cited in analysis
    s898_w1 = scored.loc[(scored["Store"] == 898) & (scored["window_name"] == "window_1")]
    s898_stat = store_stats_df.loc[store_stats_df["Store"] == 898].iloc[0]
    s898_prev_sat = s898_w1.loc[s898_w1["Date"] == pd.Timestamp("2015-01-24")].iloc[0]
    s898_weekdays = s898_w1.loc[s898_w1["DayOfWeek"] <= 5, "Sales"]

    carnival_rows = scored.loc[(scored["Date"] == pd.Timestamp("2015-02-12")) & (scored["rel_err"] > 1.0)].sort_values("rel_err", ascending=False)

    s722_w3 = scored.loc[(scored["Store"] == 722) & (scored["window_name"] == "window_3")]
    w3_cutoff = pd.Timestamp(s722_w3["window_cutoff"].iloc[0])
    s722_hist = sales_all.loc[(sales_all["Store"] == 722) & (sales_all["Date"] < w3_cutoff) & (sales_all["Sales"] > 0)]
    s722_meta = store_df.loc[store_df["Store"] == 722].iloc[0]

    case_studies = {
        "store_898_outlier": {
            "w1_weekday_min": int(s898_weekdays.min()),
            "w1_weekday_max": int(s898_weekdays.max()),
            "prev_saturday_date": "2015-01-24",
            "prev_saturday_sales": int(s898_prev_sat["Sales"]),
            "prev_saturday_pred": round(float(s898_prev_sat["Prediction"]), 1),
            "saturday_weekday_median": round(float(s898_prev_sat["weekday_median"]), 1),
            "store_3w_median_abs_rel_err_pct": round(float(s898_stat["median_abs_rel_err"] * 100), 2),
        },
        "weiberfastnacht_2015_02_12": {
            "rows_over_100pct": int(len(carnival_rows)),
            "top_stores": [int(s) for s in carnival_rows["Store"].head(5).tolist()],
            "top5_min_sales": int(carnival_rows.head(5)["Sales"].min()),
            "top5_max_sales": int(carnival_rows.head(5)["Sales"].max()),
            "top5_min_pred": round(float(carnival_rows.head(5)["Prediction"].min()), 0),
            "top5_max_pred": round(float(carnival_rows.head(5)["Prediction"].max()), 0),
            "top5_min_err_pct": round(float(carnival_rows.head(5)["rel_err"].min() * 100), 1),
            "top5_max_err_pct": round(float(carnival_rows.head(5)["rel_err"].max() * 100), 1),
        },
        "store_722_local_shift": {
            "may1_to_jun19_mean": round(float(s722_hist.loc[s722_hist["Date"] >= pd.Timestamp("2015-05-01"), "Sales"].mean()), 1),
            "pre_cutoff_28d_mean": round(float(s722_hist.loc[s722_hist["Date"] >= (w3_cutoff - pd.Timedelta(days=28)), "Sales"].mean()), 1),
            "pre_cutoff_42d_mean": round(float(s722_hist.loc[s722_hist["Date"] >= (w3_cutoff - pd.Timedelta(days=42)), "Sales"].mean()), 1),
            "w3_mean_sales": round(float(s722_w3["Sales"].mean()), 1),
            "w3_mean_pred": round(float(s722_w3["Prediction"].mean()), 1),
            "w3_bias_pct": round(float(s722_w3["rel_err"].mean() * 100), 2),
            "competition_distance": None if pd.isna(s722_meta["CompetitionDistance"]) else float(s722_meta["CompetitionDistance"]),
            "competition_open_since_year": None if pd.isna(s722_meta["CompetitionOpenSinceYear"]) else int(s722_meta["CompetitionOpenSinceYear"]),
        },
    }

    # Distinct store top picks for each mode
    def distinct_top(df_sub: pd.DataFrame, k: int = 8) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for _, r in df_sub.iterrows():
            st = int(r["Store"])
            if st in seen:
                continue
            seen.add(st)
            out.append(pack_row(r))
            if len(out) >= k:
                break
        return out

    return {
        "pooled_rows": int(len(scored)),
        "union_and_overlaps": {
            "union_rows": int(union_mask.sum()),
            "union_share_of_rows_pct": round(float(union_mask.mean() * 100), 2),
            "union_share_of_total_sq_rel_err_pct": round(float(scored.loc[union_mask, "sq_rel_err"].sum() / total_sq_err * 100), 2),
            "naive_sum_sq_rel_err_pct": round(float(
                sum(scored.loc[m, "sq_rel_err"].sum() for m in [m1_mask, m2_mask, m3_mask, m4_mask, m5_mask]) / total_sq_err * 100
            ), 2),
            "m1_and_m3_sq_rel_err_pct": round(float(scored.loc[m1_mask & m3_mask, "sq_rel_err"].sum() / total_sq_err * 100), 2),
            "m1_and_m5_sq_rel_err_pct": round(float(scored.loc[m1_mask & m5_mask, "sq_rel_err"].sum() / total_sq_err * 100), 2),
            "top_single_row_outlier": {
                **pack_row(top_outlier_row),
                "sq_rel_err_share_pct": round(float(top_outlier_row["sq_rel_err"] / total_sq_err * 100), 2),
            },
        },
        "mode1_low_sales_overprediction": {
            "rows": int(m1_mask.sum()),
            "share_of_rows_pct": round(float(m1_mask.mean() * 100), 2),
            "share_of_total_sq_rel_err_pct": round(float(scored.loc[m1_mask, "sq_rel_err"].sum() / total_sq_err * 100), 2),
            "top_examples": distinct_top(m1_df, 8),
        },
        "mode2_demand_spike_underprediction": {
            "rows": int(m2_mask.sum()),
            "share_of_rows_pct": round(float(m2_mask.mean() * 100), 2),
            "share_of_total_sq_rel_err_pct": round(float(scored.loc[m2_mask, "sq_rel_err"].sum() / total_sq_err * 100), 2),
            "top_examples": distinct_top(m2_df, 8),
        },
        "mode3_closure_holiday_boundary": {
            "rows": int(m3_mask.sum()),
            "share_of_rows_pct": round(float(m3_mask.mean() * 100), 2),
            "share_of_total_sq_rel_err_pct": round(float(scored.loc[m3_mask, "sq_rel_err"].sum() / total_sq_err * 100), 2),
            "top_examples": distinct_top(m3_df, 8),
        },
        "mode4_missing_2014_history": {
            "rows": int(m4_mask.sum()),
            "share_of_rows_pct": round(float(m4_mask.mean() * 100), 2),
            "share_of_total_sq_rel_err_pct": round(float(scored.loc[m4_mask, "sq_rel_err"].sum() / total_sq_err * 100), 2),
            "top_examples": distinct_top(m4_df, 8),
        },
        "mode5_store_regime_shift": {
            "bad_stores_count": int(len(bad_stores)),
            "bad_stores_ids": [int(s) for s in bad_stores[:15]],
            "stores_stats": shift_stores_df.head(15).to_dict(orient="records"),
            "rows": int(m5_mask.sum()),
            "share_of_rows_pct": round(float(m5_mask.mean() * 100), 2),
            "share_of_total_sq_rel_err_pct": round(float(scored.loc[m5_mask, "sq_rel_err"].sum() / total_sq_err * 100), 2),
            "top_examples": mode5_examples,
        },
        "case_studies": case_studies,
    }


def run_robustness_checks(
    cfg: dict,
    model_cfg: dict,
    full_feature_list: List[str],
    cat_cols: List[str],
    window_datasets: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.DatetimeIndex]],
) -> Dict[str, Any]:
    rob_cfg = cfg["robustness"]
    seeds = rob_cfg["seeds"]
    train_fractions = rob_cfg["train_fractions"]
    noise_sigmas = rob_cfg["noise_sigmas"]
    noise_repeats = rob_cfg["noise_repeats"]

    iterations = model_cfg["iterations"]
    depth = model_cfg["depth"]
    learning_rate = model_cfg["learning_rate"]
    base_seed = cfg["seed"]
    win_names = ["window_1", "window_2", "window_3"]

    # 1. Seed sensitivity across all 3 equal windows (5 seeds)
    print("\n--- Robustness Check 1: Random Seed Sensitivity (3 windows) ---", flush=True)
    seed_results = []
    preds_by_seed_window = {w: {} for w in win_names}
    base_models_by_window = {}

    for s in seeds:
        t0 = time.time()
        win_rmspes = []
        win_maes = []
        win_biases = []
        for win_name in win_names:
            tr, va, _, _ = window_datasets[win_name]
            model = fit_catboost(
                tr, full_feature_list, cat_cols,
                iterations=iterations, depth=depth, learning_rate=learning_rate,
                random_seed=s, verbose=0,
            )
            pred = predict(model, va, full_feature_list, cat_cols, is_catboost=True)
            m = metrics(va, pred)
            win_rmspes.append(m["rmspe"])
            win_maes.append(m["mae"])
            win_biases.append(m["bias"])
            preds_by_seed_window[win_name][s] = pred
            if s == base_seed:
                base_models_by_window[win_name] = model

        row = {
            "seed": int(s),
            "w1_rmspe": float(win_rmspes[0]),
            "w2_rmspe": float(win_rmspes[1]),
            "w3_rmspe": float(win_rmspes[2]),
            "mean_3w_rmspe": float(np.mean(win_rmspes)),
            "std_3w_rmspe": float(np.std(win_rmspes, ddof=1)),
            "w1_mae": float(win_maes[0]),
            "w2_mae": float(win_maes[1]),
            "w3_mae": float(win_maes[2]),
            "mean_3w_mae": float(np.mean(win_maes)),
            "mean_3w_bias": float(np.mean(win_biases)),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        seed_results.append(row)
        print(
            f"  seed={s}: W1={row['w1_rmspe']*100:.2f}%, W2={row['w2_rmspe']*100:.2f}%, "
            f"W3={row['w3_rmspe']*100:.2f}% | 3W Mean={row['mean_3w_rmspe']*100:.3f}%, "
            f"3W MAE={row['mean_3w_mae']:.1f} ({row['elapsed_sec']}s)",
            flush=True,
        )

    # Row-level prediction dispersion across the 5 seeds over all 3 windows pooled
    pooled_std_list = []
    pooled_cv_list = []
    for w in win_names:
        va = window_datasets[w][1]
        mask = va["Sales"].to_numpy() > 0
        mat = np.vstack([preds_by_seed_window[w][s][mask] for s in seeds])
        r_std = np.std(mat, axis=0, ddof=1)
        r_cv = r_std / np.maximum(1.0, np.mean(mat, axis=0))
        pooled_std_list.append(r_std)
        pooled_cv_list.append(r_cv)
    all_row_std = np.concatenate(pooled_std_list)
    all_row_cv = np.concatenate(pooled_cv_list)

    seed_summary = {
        "per_seed": seed_results,
        "w1_rmspe_mean": float(np.mean([r["w1_rmspe"] for r in seed_results])),
        "w1_rmspe_std": float(np.std([r["w1_rmspe"] for r in seed_results], ddof=1)),
        "w2_rmspe_mean": float(np.mean([r["w2_rmspe"] for r in seed_results])),
        "w2_rmspe_std": float(np.std([r["w2_rmspe"] for r in seed_results], ddof=1)),
        "w3_rmspe_mean": float(np.mean([r["w3_rmspe"] for r in seed_results])),
        "w3_rmspe_std": float(np.std([r["w3_rmspe"] for r in seed_results], ddof=1)),
        "mean_3w_rmspe_mean": float(np.mean([r["mean_3w_rmspe"] for r in seed_results])),
        "mean_3w_rmspe_std": float(np.std([r["mean_3w_rmspe"] for r in seed_results], ddof=1)),
        "mean_3w_mae_mean": float(np.mean([r["mean_3w_mae"] for r in seed_results])),
        "mean_3w_mae_std": float(np.std([r["mean_3w_mae"] for r in seed_results], ddof=1)),
        "row_level_pred_std_median": float(np.median(all_row_std)),
        "row_level_pred_std_p95": float(np.quantile(all_row_std, 0.95)),
        "row_level_pred_cv_median": float(np.median(all_row_cv)),
        "row_level_pred_cv_p95": float(np.quantile(all_row_cv, 0.95)),
    }

    # 2. Training size reduction (100%, 50%, 20% of training windows) across all 3 windows
    print("\n--- Robustness Check 2: Training Sample Size Reduction (All 3 windows) ---", flush=True)
    train_size_results = []
    pooled_val_df = pd.concat([window_datasets[w][1] for w in win_names], ignore_index=True)
    pooled_full_pred = np.concatenate([preds_by_seed_window[w][base_seed] for w in win_names])
    clean_3w_mean_rmspe = float(np.mean([
        metrics(window_datasets[w][1], preds_by_seed_window[w][base_seed])["rmspe"]
        for w in win_names
    ]))

    for frac in train_fractions:
        t0 = time.time()
        win_rmspes = []
        win_maes = []
        win_biases = []
        win_preds = []
        win_details = []
        w1_jan_diag = {}

        for w in win_names:
            tr, va, _, origins = window_datasets[w]
            n_total = len(origins)
            n_keep = max(1, int(round(n_total * frac)))
            start_origin = origins[-n_keep]
            sub_train = tr.loc[tr["Date"] >= start_origin].copy()

            if frac == 1.0:
                model_used = base_models_by_window[w]
                pred = preds_by_seed_window[w][base_seed]
            else:
                model_used = fit_catboost(
                    sub_train, full_feature_list, cat_cols,
                    iterations=iterations, depth=depth, learning_rate=learning_rate,
                    random_seed=base_seed, verbose=0,
                )
                pred = predict(model_used, va, full_feature_list, cat_cols, is_catboost=True)

            m_val = metrics(va, pred)
            win_rmspes.append(m_val["rmspe"])
            win_maes.append(m_val["mae"])
            win_biases.append(m_val["bias"])
            win_preds.append(pred)
            win_details.append({
                "window": w,
                "windows_used": int(n_keep),
                "total_windows": int(n_total),
                "train_start_date": str(pd.Timestamp(start_origin).date()),
                "train_end_date": str(pd.Timestamp(sub_train["Date"].max()).date()),
                "train_rows_positive": int((sub_train["Sales"] > 0).sum()),
                "rmspe": float(m_val["rmspe"]),
                "mae": float(m_val["mae"]),
                "bias": float(m_val["bias"]),
            })

            if w == "window_1":
                tr_pos = sub_train.loc[sub_train["Sales"] > 0]
                jan_mask_val = va["Date"].dt.month == 1
                jan_m = metrics(va.loc[jan_mask_val], pred[jan_mask_val.to_numpy()])
                fi_map = dict(zip(model_used.feature_names_, model_used.get_feature_importance()))
                w1_jan_diag = {
                    "jan_train_share_pct": round(float((tr_pos["Date"].dt.month == 1).mean() * 100), 2),
                    "jan_val_rmspe": float(jan_m["rmspe"]),
                    "jan_val_bias": float(jan_m["bias"]),
                    "fi_expected_promo_sales_pct": round(float(fi_map.get("expected_promo_sales", 0.0)), 2),
                    "fi_last_year_pct": round(float(fi_map.get("last_year", 0.0)), 2),
                }

        pooled_cand_pred = np.concatenate(win_preds)
        boot_3w = bootstrap_delta_rmspe(
            pooled_val_df, pooled_full_pred, pooled_cand_pred,
            samples=cfg.get("bootstrap_samples", 1000),
            seed=base_seed,
        )
        res = {
            "train_fraction": float(frac),
            "w1_rmspe": float(win_rmspes[0]),
            "w2_rmspe": float(win_rmspes[1]),
            "w3_rmspe": float(win_rmspes[2]),
            "mean_3w_rmspe": float(np.mean(win_rmspes)),
            "std_3w_rmspe": float(np.std(win_rmspes, ddof=1)),
            "mean_3w_delta_vs_100pct": float(np.mean(win_rmspes) - clean_3w_mean_rmspe),
            "mean_3w_mae": float(np.mean(win_maes)),
            "mean_3w_bias": float(np.mean(win_biases)),
            "pooled_delta_rmspe_vs_100pct": float(boot_3w["delta_rmspe_point"]),
            "pooled_delta_rmspe_95_ci": boot_3w["delta_rmspe_95_ci"],
            "excludes_zero": bool(boot_3w["excludes_zero"]),
            "w1_january_diagnostics": w1_jan_diag,
            "per_window": win_details,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        train_size_results.append(res)
        print(
            f"  frac={int(frac*100)}%: W1={res['w1_rmspe']*100:.2f}% (Jan={w1_jan_diag['jan_val_rmspe']*100:.2f}%), "
            f"W2={res['w2_rmspe']*100:.2f}%, W3={res['w3_rmspe']*100:.2f}% | "
            f"3W Mean={res['mean_3w_rmspe']*100:.2f}%, 3W MAE={res['mean_3w_mae']:.1f} ({res['elapsed_sec']}s)",
            flush=True,
        )

    # 3. Inference-time input perturbation across all 3 windows (row-level & store-level correlated noise)
    print("\n--- Robustness Check 3: Input Feature Noise & Missingness (All 3 windows) ---", flush=True)
    hist_cols_present = [c for c in HISTORICAL_SALES_FEATURES if c in full_feature_list]

    def _run_noise_suite(store_level: bool) -> List[Dict[str, Any]]:
        results = []
        mode_tag = "store-level" if store_level else "row-level"
        seed_offset = 900 if store_level else 0
        for sigma in noise_sigmas:
            rep_3w_rmspes, rep_3w_maes = [], []
            rep_w1, rep_w2, rep_w3 = [], [], []
            n_rep = 1 if sigma == 0.0 else noise_repeats
            for rep in range(n_rep):
                win_r, win_m = [], []
                for w_idx, w in enumerate(win_names):
                    va = window_datasets[w][1]
                    if sigma == 0.0:
                        pred = preds_by_seed_window[w][base_seed]
                    else:
                        rng = np.random.default_rng(base_seed + seed_offset + 100 * rep + 17 * w_idx + int(round(sigma * 1000)))
                        noisy_val = va.copy()
                        if store_level:
                            unique_stores = noisy_val["Store"].unique()
                            st_mults = pd.Series(1.0 + rng.normal(0.0, sigma, size=len(unique_stores)), index=unique_stores)
                            shared_mult = noisy_val["Store"].map(st_mults).to_numpy()
                            for col in hist_cols_present:
                                noisy_val[col] = np.maximum(0.0, noisy_val[col].to_numpy() * shared_mult)
                        else:
                            for col in hist_cols_present:
                                mult = 1.0 + rng.normal(0.0, sigma, size=len(noisy_val))
                                noisy_val[col] = np.maximum(0.0, noisy_val[col].to_numpy() * mult)

                        if "promo_uplift" in full_feature_list:
                            noisy_val["promo_uplift"] = (
                                (noisy_val["store_median_promo"] - noisy_val["store_median_no_promo"])
                                / (noisy_val["store_median_no_promo"] + 1.0)
                            )
                        if "expected_promo_sales" in full_feature_list:
                            noisy_val["expected_promo_sales"] = np.where(
                                noisy_val["Promo"] == 1,
                                noisy_val["recent_mean_promo"],
                                noisy_val["recent_mean_no_promo"],
                            )
                        if "trend" in full_feature_list and not store_level:
                            trend_std = float(va["trend"].std())
                            noisy_val["trend"] = noisy_val["trend"].to_numpy() + rng.normal(0.0, sigma * trend_std, size=len(noisy_val))
                        pred = predict(base_models_by_window[w], noisy_val, full_feature_list, cat_cols, is_catboost=True)
                    m = metrics(va, pred)
                    win_r.append(m["rmspe"])
                    win_m.append(m["mae"])

                rep_w1.append(win_r[0])
                rep_w2.append(win_r[1])
                rep_w3.append(win_r[2])
                rep_3w_rmspes.append(float(np.mean(win_r)))
                rep_3w_maes.append(float(np.mean(win_m)))

            row = {
                "sigma": float(sigma),
                "repeats": int(n_rep),
                "w1_rmspe_mean": float(np.mean(rep_w1)),
                "w2_rmspe_mean": float(np.mean(rep_w2)),
                "w3_rmspe_mean": float(np.mean(rep_w3)),
                "mean_3w_rmspe": float(np.mean(rep_3w_rmspes)),
                "std_across_repeats_rmspe": float(np.std(rep_3w_rmspes, ddof=1)) if n_rep > 1 else 0.0,
                "mean_3w_mae": float(np.mean(rep_3w_maes)),
                "delta_3w_rmspe_vs_clean": float(np.mean(rep_3w_rmspes) - clean_3w_mean_rmspe),
            }
            results.append(row)
            print(
                f"  noise ({mode_tag}) sigma={sigma*100:.0f}%: W1={row['w1_rmspe_mean']*100:.2f}%, "
                f"W2={row['w2_rmspe_mean']*100:.2f}%, W3={row['w3_rmspe_mean']*100:.2f}% | "
                f"3W Mean={row['mean_3w_rmspe']*100:.2f}% (+/-{row['std_across_repeats_rmspe']*100:.3f}%), "
                f"delta={row['delta_3w_rmspe_vs_clean']*100:+.2f} pp",
                flush=True,
            )
        return results

    noise_results = _run_noise_suite(store_level=False)
    store_noise_results = _run_noise_suite(store_level=True)

    # Random last_year dropout stress test across all 3 windows (0%, 25%, 50%, 100%)
    dropout_results = []
    for drop_rate in [0.0, 0.25, 0.50, 1.0]:
        rep_3w_rmspes = []
        rep_3w_maes = []
        rep_w1, rep_w2, rep_w3 = [], [], []
        n_rep = 1 if drop_rate in [0.0, 1.0] else noise_repeats
        for rep in range(n_rep):
            win_r = []
            win_m = []
            for w_idx, w in enumerate(win_names):
                va = window_datasets[w][1]
                if drop_rate == 0.0:
                    pred = preds_by_seed_window[w][base_seed]
                else:
                    rng = np.random.default_rng(base_seed + 500 + rep + 19 * w_idx + int(round(drop_rate * 100)))
                    corrupted = va.copy()
                    corrupted["last_year"] = corrupted["last_year"].astype(float)
                    mask = rng.random(len(corrupted)) < drop_rate
                    corrupted.loc[mask, "last_year"] = corrupted.loc[mask, "weekday_median"]
                    pred = predict(base_models_by_window[w], corrupted, full_feature_list, cat_cols, is_catboost=True)
                m = metrics(va, pred)
                win_r.append(m["rmspe"])
                win_m.append(m["mae"])
            rep_w1.append(win_r[0])
            rep_w2.append(win_r[1])
            rep_w3.append(win_r[2])
            rep_3w_rmspes.append(float(np.mean(win_r)))
            rep_3w_maes.append(float(np.mean(win_m)))

        row = {
            "drop_rate": float(drop_rate),
            "w1_rmspe_mean": float(np.mean(rep_w1)),
            "w2_rmspe_mean": float(np.mean(rep_w2)),
            "w3_rmspe_mean": float(np.mean(rep_w3)),
            "mean_3w_rmspe": float(np.mean(rep_3w_rmspes)),
            "std_across_repeats_rmspe": float(np.std(rep_3w_rmspes, ddof=1)) if n_rep > 1 else 0.0,
            "mean_3w_mae": float(np.mean(rep_3w_maes)),
            "delta_3w_rmspe_vs_clean": float(np.mean(rep_3w_rmspes) - clean_3w_mean_rmspe),
        }
        dropout_results.append(row)
        print(
            f"  last_year dropout={drop_rate*100:.0f}%: 3W Mean={row['mean_3w_rmspe']*100:.2f}%, "
            f"MAE={row['mean_3w_mae']:.1f}, delta={row['delta_3w_rmspe_vs_clean']*100:+.2f} pp",
            flush=True,
        )

    base_preds_by_window = {w: preds_by_seed_window[w][base_seed] for w in win_names}
    return {
        "seed_sensitivity": seed_summary,
        "train_size_reduction": train_size_results,
        "gaussian_noise": noise_results,
        "store_correlated_noise": store_noise_results,
        "last_year_dropout": dropout_results,
        "base_preds_by_window": base_preds_by_window,
    }


def run_hw3(config_path: Path):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    model_cfg = json.loads(Path(cfg["model_config_path"]).read_text(encoding="utf-8"))
    seed = cfg["seed"]

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sales = load_sales(Path(cfg["data_path"]))
    store = load_store(Path(cfg["store_path"]))

    feature_cols = model_cfg["feature_cols"]
    cat_cols = model_cfg["cat_cols"]
    full_feature_list = list(dict.fromkeys(cat_cols + [c for c in feature_cols if c not in cat_cols]))

    window_delta = pd.Timedelta(days=cfg["window_days"])
    cutoff = sales["Date"].max() + pd.Timedelta(days=1) - window_delta

    eval_windows = [
        ("window_1", cutoff - 4 * window_delta, "2015-01-03", "2015-02-13"),
        ("window_2", cutoff - 2 * window_delta, "2015-03-28", "2015-05-08"),
        ("window_3", cutoff, "2015-06-20", "2015-07-31"),
    ]

    print("=== Step 1: Preparing 3 equal temporal windows ===", flush=True)
    window_datasets = {}
    for win_name, win_cutoff, _, _ in eval_windows:
        w_train, w_val, w_c, w_origins = prepare_windows(
            sales.loc[sales["Date"] < (win_cutoff + window_delta)],
            cfg,
            store_df=store,
            include_store_meta=True,
            include_promo_split=True,
            include_calendar=True,
            include_noisy_7d=False,
            include_extended_features=False,
        )
        window_datasets[win_name] = (w_train, w_val, w_c, w_origins)
        print(f"  {win_name}: train={len(w_train):,} ({len(w_origins)} windows), val={len(w_val):,}", flush=True)

    print("\n=== Step 2: Running robustness checks across all 3 windows ===", flush=True)
    robustness = run_robustness_checks(cfg, model_cfg, full_feature_list, cat_cols, window_datasets)
    base_preds_by_window = robustness.pop("base_preds_by_window")

    # Build pooled validation dataframe across all 3 equal windows
    print("\n=== Step 3: Building pooled 3-window failure mode & slice diagnostics ===", flush=True)
    pooled_frames = []
    for win_name, win_cutoff, _, _ in eval_windows:
        _, va, _, _ = window_datasets[win_name]
        pred = base_preds_by_window[win_name]
        past_sales = sales.loc[sales["Date"] < win_cutoff]
        enriched = _compute_closure_context(va, past_sales)
        pred_series = pd.Series(pred, index=va.index)
        enriched["Prediction"] = pred_series.loc[enriched.index].to_numpy()
        enriched["horizon_day"] = (enriched["Date"] - win_cutoff).dt.days + 1
        enriched["horizon_week"] = ((enriched["horizon_day"] - 1) // 7) + 1
        enriched["window_name"] = win_name
        enriched["window_cutoff"] = win_cutoff
        pooled_frames.append(enriched)

    pooled_diag_df = pd.concat(pooled_frames, ignore_index=True)

    slices_data = build_all_slices(pooled_diag_df)
    store_stats_df = slices_data.pop("store_stats_df")
    failure_modes = extract_failure_modes(pooled_diag_df, store_stats_df, sales, store)

    diag_cols = [
        "window_name", "Store", "Date", "DayOfWeek", "Open", "Promo", "StateHoliday", "SchoolHoliday",
        "StoreType", "Assortment", "Sales", "Prediction",
        "horizon_day", "horizon_week", "is_day_before_closure", "is_day_after_closure",
        "last_year_available", "has_competition", "is_competition_open", "is_promo2_active",
        "store_median", "weekday_median", "recent_mean", "recent_mean_promo", "recent_mean_no_promo",
        "last_year", "trend",
    ]
    pooled_diag_df[diag_cols].to_csv(out_dir / "pooled_val_diagnostics.csv", index=False)
    # Remove old main_val_diagnostics.csv if present so artifacts stay clean
    old_diag = out_dir / "main_val_diagnostics.csv"
    if old_diag.exists():
        old_diag.unlink()
    store_stats_df.to_csv(out_dir / "store_level_metrics.csv", index=False)

    w_rmspes = [s["rmspe"] for s in slices_data["by_window_3w"]]
    w_maes = [s["mae"] for s in slices_data["by_window_3w"]]

    summary = {
        "selected_model": {
            "id": model_cfg["id"],
            "name": model_cfg["name"],
            "feature_count": len(full_feature_list),
            "config_feature_cols_count": len(model_cfg["feature_cols"]),
            "iterations": model_cfg["iterations"],
            "depth": model_cfg["depth"],
            "learning_rate": model_cfg["learning_rate"],
            "seed": seed,
            "mean_3w_rmspe": float(np.mean(w_rmspes)),
            "std_3w_rmspe": float(np.std(w_rmspes, ddof=1)),
            "mean_3w_mae": float(np.mean(w_maes)),
            "std_3w_mae": float(np.std(w_maes, ddof=1)),
            "pooled_3w_metrics": metrics(pooled_diag_df, pooled_diag_df["Prediction"].to_numpy()),
        },
        "failure_modes": failure_modes,
        "slices": slices_data,
        "robustness": robustness,
    }

    (out_dir / "errors_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved error analysis summary to {out_dir / 'errors_summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Rossmann HW3 3-window error analysis and robustness suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/hw3.json"))
    args = parser.parse_args()
    run_hw3(args.config)
