"""
visualize.py
Generates 3 publication-ready charts:

1. outputs/chart_price_indicators.png  — Close price + SMAs, RSI, MACD
2. outputs/chart_model_metrics.png     — Bar chart comparing all 3 models across
                                         MAE, RMSE, Directional Accuracy
3. outputs/chart_feature_importance.png — Horizontal bar chart of top features

Run after main.py has completed:
    python src/visualize.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── helpers ──────────────────────────────────────────────────────────────────

def _rsi(series, window=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _macd(series, fast=12, slow=26, signal=9):
    ema_fast   = series.ewm(span=fast,   adjust=False).mean()
    ema_slow   = series.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


# ── Chart 1: Price + Indicators ───────────────────────────────────────────────

def plot_price_indicators(df: pd.DataFrame, save_path: Path, last_n_days=500):
    """SMA bands on price, RSI panel, MACD panel — all on the same figure."""
    d = df.tail(last_n_days).copy()
    close = d["Close"]

    # compute
    for w in [20, 50, 200]:
        d[f"SMA_{w}"] = close.rolling(w).mean()
    d["RSI_14"]              = _rsi(close)
    macd, sig, hist          = _macd(close)
    d["MACD"], d["Signal"]   = macd.reindex(d.index), sig.reindex(d.index)
    d["Histogram"]           = hist.reindex(d.index)

    fig = plt.figure(figsize=(14, 12))
    gs  = gridspec.GridSpec(3, 1, height_ratios=[3, 1.2, 1.2], hspace=0.08)

    # ── panel 1: price + SMAs ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(d.index, close,        color="#1f77b4", lw=1.4, label="Close")
    ax1.plot(d.index, d["SMA_20"],  color="#ff7f0e", lw=1.1, ls="--", label="SMA 20")
    ax1.plot(d.index, d["SMA_50"],  color="#2ca02c", lw=1.1, ls="--", label="SMA 50")
    ax1.plot(d.index, d["SMA_200"], color="#d62728", lw=1.1, ls="--", label="SMA 200")
    ax1.set_ylabel("Price (USD)", fontsize=10)
    ax1.set_title("Silver (XAG/USD) — Price + Moving Averages, RSI & MACD", fontsize=13, pad=10)
    ax1.legend(fontsize=8, loc="upper left")
    ax1.set_xticklabels([])
    ax1.grid(alpha=0.3)

    # ── panel 2: RSI ─────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(d.index, d["RSI_14"], color="#9467bd", lw=1.2, label="RSI 14")
    ax2.axhline(70, color="red",   ls="--", lw=0.8, alpha=0.7)
    ax2.axhline(30, color="green", ls="--", lw=0.8, alpha=0.7)
    ax2.axhline(50, color="gray",  ls=":",  lw=0.6, alpha=0.5)
    ax2.fill_between(d.index, 70, 100, alpha=0.05, color="red")
    ax2.fill_between(d.index, 0,  30,  alpha=0.05, color="green")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("RSI (14)", fontsize=10)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_xticklabels([])
    ax2.grid(alpha=0.3)

    # ── panel 3: MACD ────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.plot(d.index, d["MACD"],   color="#1f77b4", lw=1.2, label="MACD")
    ax3.plot(d.index, d["Signal"], color="#ff7f0e", lw=1.2, label="Signal")
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in d["Histogram"]]
    ax3.bar(d.index, d["Histogram"], color=colors, alpha=0.5, width=1, label="Histogram")
    ax3.axhline(0, color="black", lw=0.7)
    ax3.set_ylabel("MACD", fontsize=10)
    ax3.legend(fontsize=8, loc="upper left")
    ax3.grid(alpha=0.3)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


# ── Chart 2: Model metric comparison ─────────────────────────────────────────

def plot_model_metrics(results_path: Path, save_path: Path):
    df = pd.read_csv(results_path)

    metrics = ["mae", "rmse", "directional_accuracy"]
    labels  = ["MAE (↓ better)", "RMSE (↓ better)", "Directional Accuracy (↑ better)"]
    colors  = ["#4c72b0", "#dd8452", "#55a868"]
    models  = df["model"].tolist()
    x       = np.arange(len(models))
    width   = 0.22

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Model Comparison — Cross-Validated Metrics", fontsize=13, y=1.02)

    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = df[metric].tolist()
        bars = axes[i].bar(x, vals, width=0.5, color=color, alpha=0.85, edgecolor="white")
        axes[i].set_xticks(x)
        axes[i].set_xticklabels([m.replace("_", "\n") for m in models], fontsize=9)
        axes[i].set_title(label, fontsize=10)
        axes[i].grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            axes[i].text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + max(vals)*0.01,
                         f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


# ── Chart 3: Feature importance ───────────────────────────────────────────────

def plot_feature_importance(outputs_dir: Path, save_path: Path):
    import joblib, json
    model_files = list(outputs_dir.glob("best_model_*.joblib"))
    if not model_files:
        print("No model file found. Run main.py first.")
        return
    model = joblib.load(model_files[0])
    if not hasattr(model, "feature_importances_"):
        print(f"Model ({model_files[0].stem}) has no feature_importances_. Skipping.")
        return

    with open(outputs_dir / "feature_cols.json") as f:
        cols = json.load(f)

    importances = pd.Series(model.feature_importances_, index=cols).sort_values()

    # colour-code by feature category
    def category(name):
        if "sma" in name or "close_to" in name:      return "#4c72b0"
        if "return" in name or "momentum" in name:    return "#dd8452"
        if "rsi" in name or "macd" in name:           return "#55a868"
        if "volatility" in name:                      return "#c44e52"
        if "volume" in name:                          return "#8172b2"
        return "#937860"

    bar_colors = [category(c) for c in importances.index]

    fig, ax = plt.subplots(figsize=(9, 7))
    importances.plot(kind="barh", ax=ax, color=bar_colors, edgecolor="white")
    ax.set_title("Feature Importance (Best Model)", fontsize=13)
    ax.set_xlabel("Importance score")
    ax.grid(axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(color="#4c72b0", label="Moving averages"),
        Patch(color="#dd8452", label="Lagged returns / momentum"),
        Patch(color="#55a868", label="RSI / MACD"),
        Patch(color="#c44e52", label="Volatility"),
        Patch(color="#8172b2", label="Volume"),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    data_path    = PROJECT_ROOT / "data"    / "clean_silver.csv"
    outputs_dir  = PROJECT_ROOT / "outputs"

    if not data_path.exists():
        raise FileNotFoundError(f"Data not found at {data_path}. Run main.py first.")

    df = pd.read_csv(data_path, index_col=0, parse_dates=True)

    plot_price_indicators(
        df, outputs_dir / "chart_price_indicators.png"
    )
    plot_model_metrics(
        outputs_dir / "model_comparison.csv",
        outputs_dir / "chart_model_metrics.png"
    )
    plot_feature_importance(
        outputs_dir,
        outputs_dir / "chart_feature_importance.png"
    )
    print("\nAll charts saved to outputs/")


if __name__ == "__main__":
    main()
