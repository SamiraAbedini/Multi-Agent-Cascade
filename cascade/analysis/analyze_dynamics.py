#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Aggregate & visualize multi-agent dynamics across seeds.

- Robustly parses item/round from filenames in root or *_logs/ subfolders.
- Preserves true item IDs in heatmap titles and filenames.
- Loads trust per-item (including trust_logs/) and final trust (*final_trust.csv).
- Entropy normalized to [0,1]; all heatmaps vmin=0,vmax=1; trend plots y=[0,1].
"""

import os
import re
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Config
# =========================

LABELS = ["A", "B", "C", "D", "E"]
HEATMAP_CMAP = "turbo"  # blue -> green -> yellow -> red  (use "jet" if you prefer)

# =========================
# Helpers (requested changes)
# =========================

def _normalized_entropy(p: "np.ndarray") -> float:
    """Return Shannon entropy normalized to [0,1] for a distribution p (natural logs)."""
    p = np.asarray(p, dtype=float)
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    if p.ndim == 1:
        s = p.sum()
        if s <= 0:
            return 0.0
        p = p / s
        K = p.size
        H = float(-(p * np.log(p)).sum())
        return float(H / np.log(K))
    else:
        s = p.sum(axis=-1, keepdims=True)
        s = np.where(s <= 0, 1.0, s)
        p = p / s
        K = p.shape[-1]
        H = -(p * np.log(p)).sum(axis=-1)
        out = H / float(np.log(K))
        return float(out) if np.size(out) == 1 else out

def entropy(p):
    """Normalized Shannon entropy in [0,1]."""
    return float(_normalized_entropy(p))

def _standardize_axis_limits(ax):
    """Force y-axis to [0,1] for comparability across scenarios."""
    try:
        ax.set_ylim(0, 1)
    except Exception:
        pass
    return ax

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

# =========================
# Filename parsers
# =========================
# We try several patterns, in order. The first match wins.

_PATTERNS_ITEM_ROUND = [
    # Most explicit common shapes:
    re.compile(r".*belief_after_item[_-]?(\d+)[_-]round[_-]?(\d+)\.csv$", re.IGNORECASE),
    re.compile(r".*persuasion_after_item[_-]?(\d+)[_-]round[_-]?(\d+)\.csv$", re.IGNORECASE),
    re.compile(r".*agreeableness_after_item[_-]?(\d+)[_-]round[_-]?(\d+)\.csv$", re.IGNORECASE),

    # Logs with "item_XX_round_YY":
    re.compile(r".*item[_-]?(\d+).*round[_-]?(\d+).*\.csv$", re.IGNORECASE),
]

def parse_item_round_from_path(path):
    """Return (item_id:int, round_id:int) or (None, None) if not recognized."""
    name = os.path.basename(path)
    for pat in _PATTERNS_ITEM_ROUND:
        m = pat.match(name)
        if m:
            try:
                return int(m.group(1)), int(m.group(2))
            except Exception:
                pass
    return None, None

# Trust filename patterns
_PATTERNS_TRUST_ITEM = [
    re.compile(r".*trust[_-]?after[_-]?item[_-]?(\d+)\.csv$", re.IGNORECASE),
    re.compile(r".*item[_-]?(\d+).*trust.*\.csv$", re.IGNORECASE),   # e.g., trust_logs/item_12.csv or trust_item-12.csv
    re.compile(r".*trust.*item[_-]?(\d+).*\.csv$", re.IGNORECASE),
]
_PATTERNS_TRUST_FINAL = [
    re.compile(r".*final[_-]?trust\.csv$", re.IGNORECASE),
]

def parse_trust_item_from_path(path):
    name = os.path.basename(path)
    for pat in _PATTERNS_TRUST_ITEM:
        m = pat.match(name)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass
    return None

def is_trust_final_path(path):
    name = os.path.basename(path)
    return any(pat.match(name) for pat in _PATTERNS_TRUST_FINAL)

# =========================
# Seed discovery
# =========================

def _list_seed_dirs(bases):
    """Return a list of seed directories. If a base path is already a seed, keep it."""
    seed_dirs = []
    for base in bases:
        if not os.path.isdir(base):
            continue

        # treat as seed if it contains expected logs
        has_any = any(
            len(glob.glob(os.path.join(base, pattern))) > 0
            for pattern in [
                "belief_after_item_*_round*.csv",
                "persuasion_after_item_*_round*.csv",
                "agreeableness_after_item_*_round*.csv",
                "trust_after_item_*.csv",
                "*final_trust.csv",
                os.path.join("belief_logs", "*.csv"),
                os.path.join("persuasion_logs", "*.csv"),
                os.path.join("agreeableness_logs", "*.csv"),
                os.path.join("trust_logs", "*.csv"),
            ]
        )
        if has_any:
            seed_dirs.append(base)
            continue

        # Otherwise look for numeric subfolders (e.g., 1,3,5,...) which are seeds
        subs = [d for d in glob.glob(os.path.join(base, "*"))
                if os.path.isdir(d) and os.path.basename(d).isdigit()]
        if subs:
            seed_dirs.extend(sorted(subs, key=lambda p: int(os.path.basename(p))))
    return seed_dirs

# =========================
# Loaders
# =========================

def _load_belief(seed_dir, verbose=False):
    """Return DataFrame rows: item, round, agent, A..E (floats) for this seed."""
    rows = []

    # Root-level beliefs
    for fp in glob.glob(os.path.join(seed_dir, "belief_after_item_*_round*.csv")):
        item_id, rnd = parse_item_round_from_path(fp)
        if item_id is None:
            if verbose:
                print(f"[belief:skip] cannot parse item/round from {fp}")
            continue
        _load_belief_file(fp, item_id, rnd, rows)

    # belief_logs/
    for fp in glob.glob(os.path.join(seed_dir, "belief_logs", "*.csv")):
        item_id, rnd = parse_item_round_from_path(fp)
        if item_id is None:
            if verbose:
                print(f"[belief:skip] cannot parse item/round from {fp}")
            continue
        _load_belief_file(fp, item_id, rnd, rows)

    if verbose:
        print(f"[belief] rows parsed: {len(rows)} from {seed_dir}")

    if not rows:
        return pd.DataFrame(columns=["item", "round", "agent"] + LABELS)
    return pd.DataFrame(rows)

def _load_belief_file(fp, item_id, rnd, rows):
    # try with/without header
    try:
        df = pd.read_csv(fp)
        if not set(LABELS).issubset(df.columns):
            df = pd.read_csv(fp, header=None)
            df.columns = LABELS[:df.shape[1]]
    except Exception:
        df = pd.read_csv(fp, header=None)
        df.columns = LABELS[:df.shape[1]]

    for agent_idx, r in df.reset_index().iterrows():
        row = {"item": item_id, "round": rnd, "agent": agent_idx}
        for lab in LABELS[:df.shape[1]]:
            row[lab] = float(r[lab])
        rows.append(row)

def _load_scalar_per_agent(seed_dir, subfolder_name, base_glob, verbose=False):
    """Generic loader for persuasion/agreeableness per agent."""
    prefix = subfolder_name
    rows = []

    # Root-level
    for fp in glob.glob(os.path.join(seed_dir, base_glob)):
        item_id, rnd = parse_item_round_from_path(fp)
        if item_id is None:
            if verbose:
                print(f"[{prefix}:skip] cannot parse item/round from {fp}")
            continue
        _load_scalar_file(fp, item_id, rnd, prefix, rows)

    # *_logs/
    for fp in glob.glob(os.path.join(seed_dir, f"{subfolder_name}_logs", "*.csv")):
        item_id, rnd = parse_item_round_from_path(fp)
        if item_id is None:
            if verbose:
                print(f"[{prefix}:skip] cannot parse item/round from {fp}")
            continue
        _load_scalar_file(fp, item_id, rnd, prefix, rows)

    if verbose:
        print(f"[{prefix}] rows parsed: {len(rows)} from {seed_dir}")

    if not rows:
        return pd.DataFrame(columns=["item", "round", "agent", prefix])
    return pd.DataFrame(rows)

def _load_scalar_file(fp, item_id, rnd, prefix, rows):
    try:
        df = pd.read_csv(fp)
        if df.shape[1] == 1 and (df.columns.tolist() == [df.columns[0]]):
            df = pd.read_csv(fp, header=None)
    except Exception:
        df = pd.read_csv(fp, header=None)
    vals = df.values.reshape(-1)
    for agent_idx, v in enumerate(vals):
        rows.append({"item": item_id, "round": rnd, "agent": agent_idx, prefix: float(v)})

def _load_trust(seed_dir, verbose=False):
    """Return dict item_id -> trust matrix (numpy array) for this seed.
       Supports per-item trust (root and trust_logs/) and final trust."""
    out = {}

    # Root-level per-item
    for fp in glob.glob(os.path.join(seed_dir, "trust_after_item_*.csv")):
        item = parse_trust_item_from_path(fp)
        if item is None:
            if verbose:
                print(f"[trust:skip] cannot parse item from {fp}")
            continue
        try:
            mat = pd.read_csv(fp, header=None).values.astype(float)
        except Exception:
            if verbose:
                print(f"[trust:readfail] {fp}")
            continue
        out[item] = mat

    # trust_logs/ per-item
    for fp in glob.glob(os.path.join(seed_dir, "trust_logs", "*.csv")):
        if is_trust_final_path(fp):
            continue
        item = parse_trust_item_from_path(fp)
        if item is None:
            if verbose:
                print(f"[trust:skip] cannot parse item from {fp}")
            continue
        try:
            mat = pd.read_csv(fp, header=None).values.astype(float)
        except Exception:
            if verbose:
                print(f"[trust:readfail] {fp}")
            continue
        out[item] = mat

    # final trust
    for fp in glob.glob(os.path.join(seed_dir, "*final_trust.csv")):
        if not is_trust_final_path(fp):
            continue
        try:
            mat = pd.read_csv(fp, header=None).values.astype(float)
        except Exception:
            if verbose:
                print(f"[trust:readfail] {fp}")
            continue
        out[-1] = mat  # -1 denotes final

    if verbose:
        if out:
            print(f"[trust] items found: {sorted(list(out.keys()))} from {seed_dir}")
        else:
            print(f"[trust] none found in {seed_dir}")

    return out

# =========================
# Aggregation
# =========================

def average_trust_across_seeds(trust_maps):
    """trust_maps: list[dict item->matrix]. Return dict item->avg_matrix"""
    all_items = sorted({k for d in trust_maps for k in d.keys()})
    avg = {}
    for item in all_items:
        mats = [d[item] for d in trust_maps if item in d]
        if not mats:
            continue
        stack = np.stack(mats, axis=0)
        avg[item] = stack.mean(axis=0)
    return avg

def average_belief_df(df_concat):
    """Average belief across seeds per (item, round, agent). Compute belief_max & entropy (normalized 0..1)."""
    if df_concat.empty:
        return df_concat
    group_cols = ["item", "round", "agent"]
    mean_df = df_concat.groupby(group_cols, sort=False)[LABELS].mean().reset_index()

    def _recompute(row):
        vec = row[LABELS].values.astype(float)
        row["belief_max"] = float(np.max(vec))
        row["belief_entropy"] = float(entropy(vec))  # normalized 0..1
        return row

    mean_df = mean_df.apply(_recompute, axis=1)
    return mean_df

def average_scalar_df(df_concat, value_col):
    """Average a scalar (persuasion/agreeableness) per (item, round, agent)."""
    if df_concat.empty:
        return df_concat
    group_cols = ["item", "round", "agent"]
    out = df_concat.groupby(group_cols, sort=False)[value_col].mean().reset_index()
    return out

# =========================
# Plotting
# =========================

def save_trust_heatmaps(avg_trust_map, out_dir):
    """Plot trust heatmaps per item with fixed [0,1] color scale."""
    ensure_dir(out_dir)
    for item_id in sorted(avg_trust_map.keys()):
        mat = avg_trust_map[item_id]
        plt.figure(figsize=(6, 5))
        plt.imshow(mat, vmin=0, vmax=1, cmap=HEATMAP_CMAP)
        title = f"(Averaged) Trust matrix after item {item_id}" if item_id >= 0 else "(Averaged) Trust matrix (final)"
        plt.title(title)
        plt.xlabel("speaker (j)")
        plt.ylabel("listener (i)")
        plt.colorbar()
        plt.tight_layout()
        fn = f"trust_after_item_{item_id}.png" if item_id >= 0 else "trust_final.png"
        fp = os.path.join(out_dir, fn)
        plt.savefig(fp, dpi=200)
        plt.close()

def save_belief_heatmaps(belief_df, out_dir):
    """For each item & round, plot agents x labels heatmap with [0,1] scale using the true item IDs."""
    ensure_dir(out_dir)
    if belief_df.empty:
        return
    for (item_id, rnd), g in belief_df.groupby(["item","round"], sort=False):
        agents = list(g["agent"].unique())
        agents.sort()
        mat = []
        for a in agents:
            row = g[g["agent"] == a].iloc[0]
            mat.append([float(row[l]) for l in LABELS])
        mat = np.array(mat, dtype=float)
        plt.figure(figsize=(6, 5))
        plt.imshow(mat, vmin=0, vmax=1, cmap=HEATMAP_CMAP)
        plt.title(f"(Averaged) Belief heatmap (agents x A..E)\nitem {item_id}, round {rnd}")
        plt.xlabel("label")
        plt.ylabel("agent")
        plt.xticks(range(len(LABELS)), LABELS)
        plt.colorbar()
        plt.tight_layout()
        fp = os.path.join(out_dir, f"belief_item{item_id}_round{rnd}.png")
        plt.savefig(fp, dpi=200)
        plt.close()

def plot_round_mean(df, value_col, title, out_file):
    """Plot mean over rounds with y-axis fixed to [0,1]."""
    if df.empty:
        return
    agg = df.groupby("round", sort=True)[value_col].mean().reset_index()
    plt.figure()
    plt.plot(agg["round"], agg[value_col], marker="o")
    plt.title(title)
    plt.xlabel("round")
    plt.ylabel(value_col)
    _standardize_axis_limits(plt.gca())  # lock to [0,1] after label is set
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()

# =========================
# Main
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True,
                    help="One or more base directories (scenario or seed dirs).")
    ap.add_argument("--out", required=True, help="Output directory for figures & CSVs.")
    ap.add_argument("--verbose", action="store_true",
                    help="Print what files were found and what will be plotted.")
    args = ap.parse_args()

    seed_dirs = _list_seed_dirs(args.base)
    if args.verbose:
        print(f"[diagnostic] base(s): {args.base}")
        print(f"[diagnostic] seed_dirs ({len(seed_dirs)}): {seed_dirs}")
    if not seed_dirs:
        raise SystemExit(f"No seed directories found under: {args.base}")

    trust_maps = []
    belief_concat = []
    pers_concat = []
    agree_concat = []

    for sd in seed_dirs:
        tmap = _load_trust(sd, verbose=args.verbose)
        bdf  = _load_belief(sd, verbose=args.verbose)
        pdf  = _load_scalar_per_agent(sd, "persuasion", "persuasion_after_item_*_round*.csv", verbose=args.verbose)
        adf  = _load_scalar_per_agent(sd, "agreeableness", "agreeableness_after_item_*_round*.csv", verbose=args.verbose)

        trust_maps.append(tmap)
        belief_concat.append(bdf)
        pers_concat.append(pdf)
        agree_concat.append(adf)

    belief_df_all = pd.concat(belief_concat, ignore_index=True) if belief_concat else pd.DataFrame()
    pers_df_all   = pd.concat(pers_concat,   ignore_index=True) if pers_concat   else pd.DataFrame()
    agree_df_all  = pd.concat(agree_concat,  ignore_index=True) if agree_concat  else pd.DataFrame()

    avg_trust = average_trust_across_seeds(trust_maps)
    belief_df = average_belief_df(belief_df_all)
    pers_df   = average_scalar_df(pers_df_all, "persuasion")
    agree_df  = average_scalar_df(agree_df_all, "agreeableness")

    ensure_dir(args.out)
    if not belief_df.empty:
        belief_csv = os.path.join(args.out, "belief_dynamics.csv")
        belief_df.to_csv(belief_csv, index=False)
    if not pers_df.empty:
        pers_csv = os.path.join(args.out, "persuasion_dynamics.csv")
        pers_df.to_csv(pers_csv, index=False)
    if not agree_df.empty:
        agree_csv = os.path.join(args.out, "agreeableness_dynamics.csv")
        agree_df.to_csv(agree_csv, index=False)

    figs_dir = os.path.join(args.out, "figs")
    ensure_dir(figs_dir)

    if args.verbose:
        print(f"[diagnostic] avg_trust items: {sorted(list(avg_trust.keys()))}")
        if not belief_df.empty:
            items_preview = sorted(belief_df['item'].unique())[:10]
            rounds_preview = sorted(belief_df['round'].unique())[:10]
            print(f"[diagnostic] belief_df shape: {belief_df.shape} | sample item IDs: {items_preview} | sample rounds: {rounds_preview}")
        if not pers_df.empty:
            print(f"[diagnostic] pers_df shape: {pers_df.shape}")
        if not agree_df.empty:
            print(f"[diagnostic] agree_df shape: {agree_df.shape}")

    # trust heatmaps (per-item and/or final)
    if avg_trust:
        save_trust_heatmaps(avg_trust, os.path.join(figs_dir, "trust"))

    # belief heatmaps
    if not belief_df.empty:
        save_belief_heatmaps(belief_df, os.path.join(figs_dir, "belief_heatmaps"))

    # round-wise trends (all y in [0,1])
    if not belief_df.empty:
        plot_round_mean(
            belief_df[["round", "belief_max"]], "belief_max",
            "Mean max belief by round (0–1)",
            os.path.join(figs_dir, "mean_belief_max_by_round.png"),
        )
        plot_round_mean(
            belief_df[["round", "belief_entropy"]], "belief_entropy",
            "Mean belief entropy by round (normalized 0–1)",
            os.path.join(figs_dir, "mean_belief_entropy_by_round.png"),
        )

    if not pers_df.empty:
        plot_round_mean(
            pers_df[["round", "persuasion"]], "persuasion",
            "Mean persuasion by round (0–1)",
            os.path.join(figs_dir, "mean_persuasion_by_round.png"),
        )

    if not agree_df.empty:
        plot_round_mean(
            agree_df[["round", "agreeableness"]], "agreeableness",
            "Mean agreeableness by round (0–1)",
            os.path.join(figs_dir, "mean_agreeableness_by_round.png"),
        )

    print(f"Done. Outputs in: {args.out}")

if __name__ == "__main__":
    main()
