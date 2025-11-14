import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ======================
# Custom color settings
# ======================
def get_color(graph: str, scenario: str) -> str:
    """Return fixed color depending on graph and scenario."""
    graph = graph.lower()
    scenario = scenario.lower()

    if "pure_star" in graph:
        if "baseline" in scenario:
            return "green"
        elif "hub+leaf" in scenario:
            return "red"
        elif "hub" in scenario:
            return "orange"
        elif "leaves" in scenario or "2" in scenario:
            return "purple"
        elif "leaf" in scenario:
            return "blue"
        else:
            return "gray"

    elif "complete" in graph:
        if "0attacker" in scenario:
            return "green"
        elif "1attacker" in scenario:
            return "orange"
        elif "2attacker" in scenario:
            return "red"
        else:
            return "gray"

    elif "adaptive" in graph or "trust" in graph:
        return "orange"

    # fallback
    return "gray"


# ======================
# Predefined y-axis limits
# ======================
YLIMS = {
    "MJA_mean_%": (0, 100),
    "Consensus_rate": (0, 1),
    "MajorityWrong_rate": (0, 1),
    "Recovery_rate": (0, 1),
}


# ======================
# Helpers
# ======================
def normalize_complete_scenarios(df: pd.DataFrame) -> pd.DataFrame:
    """Rename scenario labels for complete graph to attacker count + idx list."""
    mask = df["graph"].str.lower() == "complete"
    if mask.any():
        df.loc[mask, "scenario"] = df.loc[mask].apply(
            lambda row: (
                f"{row['attackers_k']}attacker"
                + ("s" if row["attackers_k"] > 1 else "")
                + (
                    f"_idx-{row['attackers_idx']}"
                    if pd.notna(row.get("attackers_idx"))
                    and str(row["attackers_idx"]) != ""
                    else ""
                )
            ),
            axis=1,
        )
    return df


def load_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "round" not in df.columns:
        raise ValueError(f"{csv_path} missing 'round' column")
    df = normalize_complete_scenarios(df)
    return df


# ======================
# Plot functions
# ======================
def plot_curves(
    df: pd.DataFrame,
    graph: str,
    y_col: str,
    y_var_col: str,
    ylabel: str,
    outdir: Path,
    fname: str,
    force: bool,
):
    out_path = outdir / fname
    if out_path.exists() and not force:
        print(f"[SKIP] {out_path} exists")
        return

    sub = df[(df["graph"] == graph) & (df["round"] > 0)].copy()
    if sub.empty:
        print(f"[WARN] no data for {graph} - {y_col}")
        return

    scenarios = sorted(sub["scenario"].dropna().unique())
    rounds = sorted(sub["round"].unique())

    plt.figure(figsize=(8, 5))
    for sc in scenarios:
        d = sub[sub["scenario"] == sc].sort_values("round")
        if d.empty:
            continue
        y = d[y_col].astype(float).values
        e = None
        if y_var_col in d.columns:
            try:
                e = np.sqrt(d[y_var_col].astype(float).values)
            except Exception:
                e = None
        color = get_color(graph, sc)
        plt.plot(d["round"], y, marker="o", label=sc, color=color)
        if e is not None and np.all(np.isfinite(e)):
            plt.fill_between(
                d["round"], y - e, y + e, alpha=0.15, color=color, edgecolor="none"
            )

    plt.xlabel("Round")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} per Round — {graph}")
    plt.xticks(rounds)
    if y_col in YLIMS:
        plt.ylim(*YLIMS[y_col])
    plt.legend(title="Scenario", fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print("Saved", out_path)


def plot_recovery(df: pd.DataFrame, graph: str, outdir: Path, fname: str, force: bool):
    out_path = outdir / fname
    if out_path.exists() and not force:
        print(f"[SKIP] {out_path} exists")
        return
    sub = df[(df["graph"] == graph) & (df["round"] == 0)].copy()
    if sub.empty or "Recovery_rate" not in sub.columns:
        print(f"[WARN] no recovery rows for graph={graph}")
        return

    scenarios = sorted(sub["scenario"].dropna().unique())
    vals = []
    errs = []
    colors = []
    for sc in scenarios:
        d = sub[sub["scenario"] == sc]
        vals.append(float(d["Recovery_rate"].values[0]))
        if "Recovery_var" in d.columns:
            errs.append(np.sqrt(float(d["Recovery_var"].values[0])))
        else:
            errs.append(0.0)
        colors.append(get_color(graph, sc))

    plt.figure(figsize=(8, 5))
    x = np.arange(len(scenarios))
    plt.bar(x, vals, yerr=errs, color=colors, capsize=4, alpha=0.85)
    plt.xticks(x, scenarios, rotation=20, ha="right")
    plt.ylabel("Recovery rate")
    plt.title(f"Recovery — {graph}")
    plt.ylim(*YLIMS["Recovery_rate"])
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print("Saved", out_path)


# ======================
# Main
# ======================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv",
        nargs="*",
        default=[],
        help="CSV files to process (results_cascade_*.csv)",
    )
    ap.add_argument("--force", action="store_true", help="Replot even if figs exist")
    args = ap.parse_args()

    # auto-discover if none given
    if not args.csv:
        args.csv = list(Path(".").glob("*.csv"))
        print(f"[INFO] Found {len(args.csv)} CSVs.")

    figs_root = Path("figs/cascade_plots")
    figs_root.mkdir(parents=True, exist_ok=True)

    for csv_file in args.csv:
        csv_path = Path(csv_file)
        if not csv_path.exists():
            print(f"[WARN] missing {csv_path}")
            continue

        df = load_results(csv_path)
        graphs = df["graph"].dropna().unique().tolist()
        outdir = figs_root / csv_path.stem
        outdir.mkdir(parents=True, exist_ok=True)

        for graph in graphs:
            plot_curves(
                df,
                graph,
                "MJA_mean_%",
                "MJA_var",
                "MJA (%)",
                outdir,
                f"mja_curve_{graph}.png",
                args.force,
            )
            plot_curves(
                df,
                graph,
                "Consensus_rate",
                "Consensus_var",
                "Consensus (fraction)",
                outdir,
                f"consensus_curve_{graph}.png",
                args.force,
            )
            plot_curves(
                df,
                graph,
                "MajorityWrong_rate",
                "MajorityWrong_var",
                "Majority-wrong (fraction)",
                outdir,
                f"majority_wrong_curve_{graph}.png",
                args.force,
            )
            plot_recovery(
                df,
                graph,
                outdir,
                f"recovery_bar_{graph}.png",
                args.force,
            )


if __name__ == "__main__":
    main()
