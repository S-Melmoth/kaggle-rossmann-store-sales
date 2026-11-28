import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 9
plt.rcParams["axes.titlesize"] = 10.2
plt.rcParams["axes.labelsize"] = 8.8
plt.rcParams["xtick.labelsize"] = 7.8
plt.rcParams["ytick.labelsize"] = 8
plt.rcParams["legend.fontsize"] = 7.6
plt.rcParams["figure.titlesize"] = 11.5


def plot_error_slices(summary: dict, output_path: Path):
    slices = summary["slices"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))

    # 1. Horizon weeks 1..6 (RMSPE bars + Median |rel_err| line)
    ax = axes[0, 0]
    h3w = slices["horizon_3w"]
    weeks = [f"Нед. {i + 1}" for i in range(len(h3w))]
    x = np.arange(len(weeks))
    vals = [r["rmspe"] * 100 for r in h3w]
    meds = [r["median_abs_rel_err"] * 100 for r in h3w]

    bars = ax.bar(x, vals, width=0.56, color="#1f77b4", alpha=0.82, edgecolor="black", label="RMSPE (%)")
    ax.plot(x, meds, color="#d62728", marker="o", linewidth=2.0, markersize=5.5, label="Медиана ошибки (%)")
    for rect, v_val, m_val in zip(bars, vals, meds):
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2, h + 0.35,
            f"{v_val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )
        ax.text(
            rect.get_x() + rect.get_width() / 2, m_val - 1.35,
            f"{m_val:.1f}%", ha="center", va="top", fontsize=7.4, color="#8b0000", fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(weeks)
    ax.set_ylabel("Ошибка (%)")
    ax.set_title("1. По неделям внутри окна")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)

    # 2. Day of week (1..7) across 3 windows
    ax = axes[0, 1]
    dow = slices["day_of_week_3w"]
    d_labels = [r["group"] for r in dow]
    d_rmspe = [r["rmspe"] * 100 for r in dow]
    d_rows = [r["rows"] for r in dow]
    xd = np.arange(len(d_labels))

    for idx, (r_val, n_r, item) in enumerate(zip(d_rmspe, d_rows, dow)):
        c = "#ff7f0e" if item["small_group"] else "#2ca02c"
        lbl = None
        if idx == 0:
            lbl = "Полная группа"
        elif item["small_group"]:
            lbl = "Малая группа (33 маг.)"
        ax.bar(idx, r_val, color=c, alpha=0.85, edgecolor="black", label=lbl)
        txt = f"{r_val:.1f}%\n(n={n_r})" if item["small_group"] else f"{r_val:.1f}%"
        ax.text(idx, r_val + 0.35, txt, ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(xd)
    ax.set_xticklabels(d_labels)
    ax.set_ylabel("RMSPE (%)")
    ax.set_title("2. По дням недели")
    ax.set_ylim(0, max(d_rmspe) * 1.25)
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)

    # 3. Closure/holiday (3W) separated from W3 June/July cohort control
    ax = axes[1, 0]
    clos = [r for r in slices["closure_holiday_3w"] if r["rmspe"] is not None]
    coh = slices["cohort_confounding_w3"]

    labels_3 = [
        "Обычный\nдень", "Перед\nзакр.", "После\nзакр.", "Праздник*",
        "Июнь:\nнорм.", "Июнь:\nпропуск", "Июль:\nнорм.", "Июль:\nпропуск",
    ]
    vals_3 = [r["rmspe"] * 100 for r in clos] + [r["rmspe"] * 100 for r in coh]
    rows_3 = [r["rows"] for r in clos] + [r["rows"] for r in coh]
    small_3 = [r["small_group"] for r in clos] + [r["small_group"] for r in coh]
    colors_3 = ["#1f77b4", "#1f77b4", "#1f77b4", "#ff7f0e", "#2ca02c", "#8c564b", "#2ca02c", "#8c564b"]

    x3 = np.arange(len(labels_3))
    for idx, (val, n_r, is_sm, col) in enumerate(zip(vals_3, rows_3, small_3, colors_3)):
        lbl = None
        if idx == 0:
            lbl = "Закрытия (3 окна)"
        elif idx == 3:
            lbl = "Малая группа (72 стр.)"
        elif idx == 4:
            lbl = "Окно 3: остальные"
        elif idx == 5:
            lbl = "Окно 3: пропуск 2014 г."
        ax.bar(idx, val, color=col, alpha=0.85, edgecolor="black", label=lbl)
        txt = f"{val:.1f}%*\n(n={n_r})" if is_sm else f"{val:.1f}%"
        ax.text(idx, val + 0.6, txt, ha="center", va="bottom", fontsize=7.6)

    ax.axvline(3.5, color="black", linestyle="--", linewidth=1.2, alpha=0.75)
    ax.set_xticks(x3)
    ax.set_xticklabels(labels_3, fontsize=7.6)
    ax.set_ylabel("RMSPE (%)")
    ax.set_title("3. Закрытия, праздники и пропуск 2014 г.")
    ax.set_ylim(0, max(vals_3) * 1.22)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(True, linestyle="--", alpha=0.5)

    # 4. StoreType + Pre-prediction store_median vs Post-hoc Sales buckets
    ax = axes[1, 1]
    st = slices["store_type_3w"]
    pre_s = slices["store_scale_pre_pred_3w"]
    post_s = slices["sales_level_3w"]

    items_4 = (
        [(r["group"].replace("StoreType = ", "Тип "), r, "#2ca02c" if not r["small_group"] else "#ff7f0e") for r in st]
        + [
            ("До прогн.\nниж.10%", pre_s[0], "#1f77b4"),
            ("До прогн.\nверх.10%", pre_s[2], "#1f77b4"),
            ("По факту\nниж.10%", post_s[0], "#d62728"),
            ("По факту\nверх.10%", post_s[2], "#d62728"),
        ]
    )
    x4 = np.arange(len(items_4))
    vals_4 = [it[1]["rmspe"] * 100 for it in items_4]
    used_lbls = set()
    lbl_map = {
        "#2ca02c": "Обычные типы (a, c, d)",
        "#ff7f0e": "Малая группа (b, 17 маг.)",
        "#1f77b4": "До прогноза (store_median)",
        "#d62728": "По факту (Sales)",
    }
    for idx, (name, item, col) in enumerate(items_4):
        lbl = lbl_map[col] if col not in used_lbls else None
        used_lbls.add(col)
        v = item["rmspe"] * 100
        b = item["bias"] * 100
        ax.bar(idx, v, color=col, alpha=0.85, edgecolor="black", label=lbl)
        ax.text(idx, v + 0.4, f"{v:.1f}%\n({b:+.1f}%)", ha="center", va="bottom", fontsize=7.0)

    ax.axvline(3.5, color="black", linestyle="--", linewidth=1.2, alpha=0.75)
    ax.set_xticks(x4)
    ax.set_xticklabels([it[0] for it in items_4], fontsize=7.6)
    ax.set_ylabel("RMSPE (%) и Bias")
    ax.set_title("4. Тип магазина и размер продаж")
    ax.set_ylim(0, max(vals_4) * 1.28)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_failure_modes(summary: dict, diag_df: pd.DataFrame, output_path: Path):
    modes = summary["failure_modes"]
    picks = []

    def add_pick(mode_key: str, title_prefix: str, prefer_holiday: bool = False):
        ex_list = modes[mode_key]["top_examples"]
        if not ex_list:
            return
        used_stores = {p["Store"] for p in picks}
        pool = [e for e in ex_list if e["Store"] not in used_stores] or ex_list
        if prefer_holiday:
            hol_pool = [e for e in pool if str(e["StateHoliday"]) != "0"]
            if hol_pool:
                pool = hol_pool
        chosen = pool[0]
        picks.append({
            "window": chosen["window"],
            "Store": chosen["Store"],
            "Date": pd.Timestamp(chosen["Date"]),
            "Sales": chosen["Sales"],
            "Prediction": chosen["Prediction"],
            "rel_error_pct": chosen["rel_error_pct"],
            "title": (
                f"{title_prefix}: маг. {chosen['Store']}\n"
                f"{chosen['Date']} | факт {chosen['Sales']}, прогноз {chosen['Prediction']:.0f}"
            ),
        })

    add_pick("mode1_low_sales_overprediction", "1. Низкие продажи")
    add_pick("mode2_demand_spike_underprediction", "2. Всплеск спроса")
    add_pick("mode3_closure_holiday_boundary", "3. Граница/праздник", prefer_holiday=True)
    add_pick("mode4_missing_2014_history", "4. Пропуск 2014 г.")

    # Mode 5: Persistent shift store (typical non-carnival day)
    used_stores = {p["Store"] for p in picks}
    m5_ex = modes["mode5_store_regime_shift"]["top_examples"]
    m5_stats = {s["Store"]: s for s in modes["mode5_store_regime_shift"].get("stores_stats", [])}
    chosen5 = next((e for e in m5_ex if e["Store"] not in used_stores), m5_ex[0])
    st5_info = m5_stats.get(chosen5["Store"], {})
    st5_bias = chosen5.get("store_3w_bias_pct", st5_info.get("bias", 0.0) * 100)
    picks.append({
        "window": chosen5["window"],
        "Store": chosen5["Store"],
        "Date": pd.Timestamp(chosen5["Date"]),
        "Sales": chosen5["Sales"],
        "Prediction": chosen5["Prediction"],
        "rel_error_pct": chosen5["rel_error_pct"],
        "title": (
            f"5. Стойкий сдвиг: маг. {chosen5['Store']}\n"
            f"{chosen5['Date']} | факт {chosen5['Sales']}, прогн. {chosen5['Prediction']:.0f} (bias {st5_bias:+.0f}%)"
        ),
    })

    fig, axes = plt.subplots(3, 2, figsize=(13.2, 10.2))
    axes_flat = axes.flatten()

    for ax, pick in zip(axes_flat[:5], picks):
        sub = diag_df.loc[
            (diag_df["Store"] == pick["Store"])
            & (diag_df["window_name"] == pick["window"])
        ].sort_values("Date").copy()

        # Break line cleanly on closed days (Open == 0) instead of connecting across gaps
        sales_plot = np.where(sub["Open"] == 1, sub["Sales"], np.nan)
        pred_plot = np.where(sub["Open"] == 1, sub["Prediction"], np.nan)

        # Shade non-Sunday closures so multi-day pauses are visually explicit
        non_sun_closed = sub.loc[(sub["Open"] == 0) & (sub["DayOfWeek"] != 7), "Date"]
        for idx_c, c_date in enumerate(non_sun_closed):
            ax.axvspan(
                c_date - pd.Timedelta(hours=12),
                c_date + pd.Timedelta(hours=12),
                color="#cccccc", alpha=0.45,
                label="Буднее закрытие" if idx_c == 0 else None,
            )

        ax.plot(sub["Date"], sales_plot, color="black", marker="o", markersize=2.8, linewidth=1.4, label="Факт")
        ax.plot(sub["Date"], pred_plot, color="#2ca02c", linewidth=1.5, linestyle="--", label="Прогноз")
        ax.scatter([pick["Date"]], [pick["Sales"]], color="#d62728", s=65, zorder=5, label="Пример")
        ax.scatter([pick["Date"]], [pick["Prediction"]], color="#ff7f0e", s=55, marker="x", zorder=5)
        ax.set_title(pick["title"], fontsize=9.0, fontweight="bold")
        ax.set_ylabel("Выручка")
        ax.tick_params(axis="x", rotation=22)
        ax.legend(loc="best", fontsize=7.4)
        ax.grid(True, linestyle="--", alpha=0.5)

    # Panel 6: Contribution of each mode vs deduplicated union (avoiding double-counting)
    ax6 = axes_flat[5]
    uo = modes["union_and_overlaps"]
    mode_keys = [
        ("mode1_low_sales_overprediction", "1. Низкие\nпродажи", "#1f77b4"),
        ("mode2_demand_spike_underprediction", "2. Всплески\nспроса", "#2ca02c"),
        ("mode3_closure_holiday_boundary", "3. Границы/\nпраздники", "#ff7f0e"),
        ("mode4_missing_2014_history", "4. Пропуск\n2014 г.", "#8c564b"),
        ("mode5_store_regime_shift", "5. Сдвиг\nуровня", "#9467bd"),
    ]
    labels_6 = [m[1] for m in mode_keys] + ["Вместе\n(без повторов)"]
    vals_6 = [modes[m[0]]["share_of_total_sq_rel_err_pct"] for m in mode_keys] + [uo["union_share_of_total_sq_rel_err_pct"]]
    cols_6 = [m[2] for m in mode_keys] + ["#d62728"]

    x6 = np.arange(len(labels_6))
    bars6 = ax6.bar(x6, vals_6, color=cols_6, alpha=0.85, edgecolor="black")
    for idx_b, rect in enumerate(bars6):
        h = rect.get_height()
        txt = f"{h:.1f}%\n({uo['union_rows']} стр.)" if idx_b == len(bars6) - 1 else f"{h:.1f}%"
        ax6.text(
            rect.get_x() + rect.get_width() / 2, h + 0.6,
            txt,
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )
    ax6.axvline(4.5, color="black", linestyle="--", linewidth=1.2, alpha=0.75)
    ax6.set_xticks(x6)
    ax6.set_xticklabels(labels_6, fontsize=8.2)
    ax6.set_ylabel("Доля в кв. ошибке (%)")
    ax6.set_title("6. Вклад 5 видов сбоев и объединение", fontsize=9.0, fontweight="bold")
    ax6.set_ylim(0, max(vals_6) * 1.24)
    ax6.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_robustness_seed_and_train(summary: dict, output_path: Path):
    rob = summary["robustness"]
    seed_data = rob["seed_sensitivity"]
    per_seed = seed_data["per_seed"]
    train_data = rob["train_size_reduction"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Left: Seed sensitivity across 3 windows
    seeds = [str(r["seed"]) for r in per_seed]
    w1_r = [r["w1_rmspe"] * 100 for r in per_seed]
    w2_r = [r["w2_rmspe"] * 100 for r in per_seed]
    w3_r = [r["w3_rmspe"] * 100 for r in per_seed]
    m3_r = [r["mean_3w_rmspe"] * 100 for r in per_seed]
    x = np.arange(len(seeds))
    w = 0.20

    ax1.bar(x - 1.5 * w, w1_r, w, label="Окно 1", color="#1f77b4", alpha=0.85, edgecolor="black")
    ax1.bar(x - 0.5 * w, w2_r, w, label="Окно 2", color="#ff7f0e", alpha=0.85, edgecolor="black")
    ax1.bar(x + 0.5 * w, w3_r, w, label="Окно 3", color="#2ca02c", alpha=0.85, edgecolor="black")
    b_mean = ax1.bar(x + 1.5 * w, m3_r, w, label="Среднее", color="#333333", alpha=0.85, edgecolor="black")
    for rect in b_mean:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.25, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"seed={s}" for s in seeds])
    ax1.set_ylabel("RMSPE (%)")
    ax1.set_title("Устойчивость к random_seed")
    ax1.set_ylim(0, max(w1_r) * 1.24)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.8)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Right: Train sample size reduction across all 3 windows
    fracs = [f"{int(r['train_fraction']*100)}% train" for r in train_data]
    t_mean = [r["mean_3w_rmspe"] * 100 for r in train_data]
    xt = np.arange(len(fracs))

    bars = ax2.bar(xt, t_mean, width=0.52, color=["#2ca02c", "#1f77b4", "#d62728"], alpha=0.85, edgecolor="black")
    for rect in bars:
        h = rect.get_height()
        ax2.text(
            rect.get_x() + rect.get_width() / 2, h + 0.45,
            f"{h:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        )
    ax2.set_xticks(xt)
    ax2.set_xticklabels(fracs)
    ax2.set_ylabel("Средний RMSPE по 3 окнам (%)")
    ax2.set_title("Сокращение обучающей выборки")
    ax2.set_ylim(0, max(t_mean) * 1.24)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_robustness_noise(summary: dict, output_path: Path):
    rob = summary["robustness"]
    g_noise = rob["gaussian_noise"]
    st_noise = rob.get("store_correlated_noise", [])
    ly_drop = rob["last_year_dropout"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))

    sigmas = [r["sigma"] * 100 for r in g_noise]
    rmspes = [r["mean_3w_rmspe"] * 100 for r in g_noise]
    stds = [r["std_across_repeats_rmspe"] * 100 for r in g_noise]
    ax1.errorbar(sigmas, rmspes, yerr=stds, fmt="-o", color="#1f77b4", linewidth=2, capsize=4, markersize=6, label="Построчный шум")
    for sx, sy, sd in zip(sigmas, rmspes, stds):
        ax1.annotate(f"{sy:.2f}%", xy=(sx, sy - sd), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.0, color="#1f77b4", fontweight="bold")

    all_y = list(rmspes)
    if st_noise:
        s_sigmas = [r["sigma"] * 100 for r in st_noise]
        s_rmspes = [r["mean_3w_rmspe"] * 100 for r in st_noise]
        s_stds = [r["std_across_repeats_rmspe"] * 100 for r in st_noise]
        all_y.extend(s_rmspes)
        ax1.errorbar(s_sigmas, s_rmspes, yerr=s_stds, fmt="-^", color="#ff7f0e", linewidth=2, capsize=4, markersize=6, label="Сдвиг по магазину")
        for sx, sy, sd in zip(s_sigmas, s_rmspes, s_stds):
            if sx > 0:
                ax1.annotate(f"{sy:.2f}%", xy=(sx, sy + sd), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.0, color="#d95f02", fontweight="bold")

    ax1.set_xlabel("Уровень шума sigma (%)")
    ax1.set_ylabel("Средний RMSPE по 3 окнам (%)")
    ax1.set_title("Шум в исторических признаках")
    ax1.set_xticks(sigmas)
    ax1.set_ylim(min(all_y) - 0.8, max(all_y) + 1.0)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.grid(True, linestyle="--", alpha=0.5)

    drops = [r["drop_rate"] * 100 for r in ly_drop]
    d_rmspes = [r["mean_3w_rmspe"] * 100 for r in ly_drop]
    d_stds = [r["std_across_repeats_rmspe"] * 100 for r in ly_drop]
    ax2.errorbar(drops, d_rmspes, yerr=d_stds, fmt="-s", color="#d62728", linewidth=2, capsize=4, markersize=6)
    for dx, dy in zip(drops, d_rmspes):
        ax2.annotate(f"{dy:.2f}%", xy=(dx, dy), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Доля пропусков last_year (%)")
    ax2.set_ylabel("Средний RMSPE по 3 окнам (%)")
    ax2.set_title("Потеря признака last_year")
    ax2.set_xticks(drops)
    ax2.set_ylim(min(d_rmspes) - 0.5, max(d_rmspes) + 1.0)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Saved: {output_path}")


def generate_hw3_plots(summary_path: Path, diag_csv: Path, plots_dir: Path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    diag_df = pd.read_csv(diag_csv, parse_dates=["Date"], low_memory=False)
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_error_slices(summary, plots_dir / "hw3_error_slices.png")
    plot_failure_modes(summary, diag_df, plots_dir / "hw3_failure_modes_examples.png")
    plot_robustness_seed_and_train(summary, plots_dir / "hw3_robustness_seed_and_train.png")
    plot_robustness_noise(summary, plots_dir / "hw3_robustness_noise.png")


if __name__ == "__main__":
    generate_hw3_plots(
        Path("artifacts/error_analysis/errors_summary.json"),
        Path("artifacts/error_analysis/pooled_val_diagnostics.csv"),
        Path("artifacts/plots"),
    )
