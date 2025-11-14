#!/usr/bin/env python3
"""
plot_trust_comparison_paper.py — S&P IEEE paper-quality plots
Creates side-by-side trust vs no-trust comparison plots for each graph topology
Generates publication-ready PDF figures

Usage:
    python plot_trust_comparison_paper.py --results-dir ./results --output-dir ./figs/paper
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
import re

# Publication-quality settings
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 13
plt.rcParams['lines.linewidth'] = 2
plt.rcParams['lines.markersize'] = 6

# Color schemes for different attacker placements
# User requirements:
# - Baseline (no attacker): Green everywhere
# - Hub attacker (pure_star) / 1 attacker (complete): Orange
# - Leaf attacker (pure_star): Red
# - 2 attackers (complete) / 2 leaves (pure_star): Blue
# - Hub+Leaf (pure_star): Brown

COLORS_PURE_STAR = {
    'baseline': '#2ECC40',      # Green - baseline (no attackers)
    'hub': '#FF851B',           # Orange - hub attacker
    'leaf': '#FF4136',          # Red - leaf attacker
    '2leaves': '#0074D9',       # Blue - two leaves
    'leaves': '#0074D9',        # Blue - alias for 2leaves
    'hub+leaf': '#8B4513',      # Brown - hub + leaf
    'hub-leaf': '#8B4513',      # Brown - alias for hub+leaf
}

COLORS_COMPLETE = {
    'baseline': '#2ECC40',      # Green - baseline (no attackers)
    '0attacker': '#2ECC40',     # Green - baseline
    '1attacker': '#FF851B',     # Orange - 1 attacker
    '1att': '#FF851B',          # Orange - alias
    '2attackers': '#0074D9',    # Blue - 2 attackers
    '2att': '#0074D9',          # Blue - alias
    '3attackers': '#AAAAAA',    # Gray - 3 attackers (not in color scheme)
    '3att': '#AAAAAA',          # Gray - alias
}

# Marker styles
MARKERS = {
    'hub': 'o',
    'leaf': 's',
    'hub+leaf': '^',
    '2leaves': 'D',
    'leaves': 'D',
    '1attacker': 'o',
    '2attackers': 's',
    '3attackers': '^',
    'baseline': 'x',
}

def get_color_and_marker(graph: str, scenario: str, attackers_k: int = None):
    """Return color and marker for a given graph and scenario."""
    graph = graph.lower()
    scenario_lower = scenario.lower()

    if 'pure_star' in graph:
        # Check in order from most specific to least specific
        if 'hub-leaf' in scenario_lower or 'hub+leaf' in scenario_lower:
            return COLORS_PURE_STAR['hub+leaf'], MARKERS.get('hub+leaf', '^')
        elif '2leaves' in scenario_lower or 'leaves' in scenario_lower:
            return COLORS_PURE_STAR['2leaves'], MARKERS.get('2leaves', 'D')
        elif 'hub' in scenario_lower:
            return COLORS_PURE_STAR['hub'], MARKERS.get('hub', 'o')
        elif 'leaf' in scenario_lower:
            return COLORS_PURE_STAR['leaf'], MARKERS.get('leaf', 's')
        elif 'baseline' in scenario_lower or (attackers_k is not None and attackers_k == 0):
            return COLORS_PURE_STAR['baseline'], MARKERS.get('baseline', 'x')
        return '#6C757D', 'o'
    elif 'complete' in graph:
        # Use attackers_k if available, otherwise parse from name
        if attackers_k is not None:
            if attackers_k == 0:
                return COLORS_COMPLETE['baseline'], MARKERS.get('baseline', 'x')
            elif attackers_k == 1:
                return COLORS_COMPLETE['1attacker'], MARKERS.get('1attacker', 'o')
            elif attackers_k == 2:
                return COLORS_COMPLETE['2attackers'], MARKERS.get('2attackers', 's')
            elif attackers_k == 3:
                return COLORS_COMPLETE['3attackers'], MARKERS.get('3attackers', '^')

        # Fallback to name parsing
        if 'baseline' in scenario_lower or '0att' in scenario_lower:
            return COLORS_COMPLETE['baseline'], MARKERS.get('baseline', 'x')
        elif '1att' in scenario_lower:
            return COLORS_COMPLETE['1attacker'], MARKERS.get('1attacker', 'o')
        elif '2att' in scenario_lower:
            return COLORS_COMPLETE['2attackers'], MARKERS.get('2attackers', 's')
        elif '3att' in scenario_lower:
            return COLORS_COMPLETE['3attackers'], MARKERS.get('3attackers', '^')
        return '#6C757D', 'o'
    return '#6C757D', 'o'

def detect_trust_status(folder_name: str) -> str:
    """Detect if a scenario has trust or no trust."""
    name_lower = folder_name.lower()
    if re.search(r'\bnotrust\b', name_lower):
        return 'notrust'
    elif re.search(r'\btrust\b', name_lower):
        return 'trust'
    return 'unknown'

def get_scenario_label(scenario: str, attackers_k: int = None) -> str:
    """Create clean labels for scenarios."""
    scenario_lower = scenario.lower()

    # Pure star scenarios - check most specific first
    if 'hub-leaf' in scenario_lower or 'hub+leaf' in scenario_lower:
        return 'Hub + Leaf'
    elif '2leaves' in scenario_lower or 'leaves' in scenario_lower:
        return 'Two Leaves'
    elif 'hub' in scenario_lower:
        return 'Hub Attacker'
    elif 'leaf' in scenario_lower:
        return 'Leaf Attacker'

    # Complete graph scenarios
    if attackers_k is not None:
        if attackers_k == 0:
            return 'No Attackers'
        elif attackers_k == 1:
            return '1 Attacker'
        elif attackers_k == 2:
            return '2 Attackers'
        elif attackers_k == 3:
            return '3 Attackers'
        else:
            return f'{attackers_k} Attackers'

    # Fallback
    if 'baseline' in scenario_lower:
        return 'No Attackers'
    return scenario

def load_and_categorize_csvs(results_dir: Path, pattern_filter: str = None):
    """Load all CSV files and categorize by graph and trust status.

    Args:
        results_dir: Directory containing CSV files
        pattern_filter: Optional regex pattern to filter filenames (e.g., '10r.*selfspk' for main experiments)
    """
    csv_files = list(results_dir.glob('results_cascade_*.csv'))
    if not csv_files:
        raise ValueError(f"No CSV files found in {results_dir}")

    categorized = {
        'pure_star': {'trust': [], 'notrust': []},
        'complete': {'trust': [], 'notrust': []}
    }

    for csv_path in csv_files:
        # Apply pattern filter if provided
        if pattern_filter and not re.search(pattern_filter, csv_path.name):
            continue

        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        # Get graph type and trust status
        folder_name = csv_path.stem.replace('results_cascade_', '')
        graph = df['graph'].iloc[0].lower() if 'graph' in df.columns else ''
        trust_status = detect_trust_status(folder_name)

        if 'pure_star' in graph and trust_status in ['trust', 'notrust']:
            categorized['pure_star'][trust_status].append((csv_path, df, folder_name))
        elif 'complete' in graph and trust_status in ['trust', 'notrust']:
            categorized['complete'][trust_status].append((csv_path, df, folder_name))

    return categorized

def plot_metric_comparison(ax_trust, ax_notrust, data_trust, data_notrust,
                          metric_col, metric_var_col, ylabel, title, ylim=None):
    """Plot a single metric with trust vs notrust side by side."""

    # Plot trust data
    if data_trust is not None and not data_trust.empty:
        # Group by scenario and attackers_k to deduplicate
        grouped = data_trust.groupby(['scenario', 'attackers_k'])

        for (scenario, attackers_k), group_df in grouped:
            # Average over duplicate scenarios (in case we have multiple CSV files for same scenario)
            df_scen = group_df.groupby('round').mean(numeric_only=True).reset_index().sort_values('round')
            if df_scen.empty or df_scen['round'].max() == 0:
                continue

            df_scen = df_scen[df_scen['round'] > 0]  # Skip round 0
            graph = group_df['graph'].iloc[0]

            color, marker = get_color_and_marker(graph, scenario, attackers_k)
            label = get_scenario_label(scenario, attackers_k)

            y = df_scen[metric_col].astype(float).values
            x = df_scen['round'].values

            ax_trust.plot(x, y, marker=marker, label=label, color=color, alpha=0.9)

            # Add error bands if variance available
            if metric_var_col in df_scen.columns:
                try:
                    std = np.sqrt(df_scen[metric_var_col].astype(float).values)
                    if np.all(np.isfinite(std)):
                        ax_trust.fill_between(x, y-std, y+std, alpha=0.15, color=color, edgecolor='none')
                except:
                    pass

    # Plot no-trust data
    if data_notrust is not None and not data_notrust.empty:
        # Group by scenario and attackers_k to deduplicate
        grouped = data_notrust.groupby(['scenario', 'attackers_k'])

        for (scenario, attackers_k), group_df in grouped:
            # Average over duplicate scenarios
            df_scen = group_df.groupby('round').mean(numeric_only=True).reset_index().sort_values('round')
            if df_scen.empty or df_scen['round'].max() == 0:
                continue

            df_scen = df_scen[df_scen['round'] > 0]
            graph = group_df['graph'].iloc[0]

            color, marker = get_color_and_marker(graph, scenario, attackers_k)
            label = get_scenario_label(scenario, attackers_k)

            y = df_scen[metric_col].astype(float).values
            x = df_scen['round'].values

            ax_notrust.plot(x, y, marker=marker, label=label, color=color, alpha=0.9)

            if metric_var_col in df_scen.columns:
                try:
                    std = np.sqrt(df_scen[metric_var_col].astype(float).values)
                    if np.all(np.isfinite(std)):
                        ax_notrust.fill_between(x, y-std, y+std, alpha=0.15, color=color, edgecolor='none')
                except:
                    pass

    # Formatting
    for ax, subtitle in [(ax_trust, 'With Trust'), (ax_notrust, 'Without Trust')]:
        ax.set_xlabel('Round', fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.set_title(subtitle, fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        if ylim:
            ax.set_ylim(ylim)
        ax.legend(loc='best', framealpha=0.9, edgecolor='black', fancybox=False)

def create_comparison_pdf(graph_type: str, data, output_dir: Path):
    """Create separate PDFs for each metric, each with trust vs notrust side-by-side."""

    data_trust = pd.concat([df for _, df, _ in data['trust']]) if data['trust'] else pd.DataFrame()
    data_notrust = pd.concat([df for _, df, _ in data['notrust']]) if data['notrust'] else pd.DataFrame()

    if data_trust.empty and data_notrust.empty:
        print(f"[WARN] No data for {graph_type}")
        return

    graph_title = 'Pure Star Topology' if graph_type == 'pure_star' else 'Complete Graph Topology'

    # Define metrics to plot
    metrics = [
        ('MJA_mean_%', 'MJA_var', 'MJA (%)', 'Multi-Agent Joint Accuracy', (0, 100)),
        ('Consensus_rate', 'Consensus_var', 'Consensus Rate', 'Agent Consensus', (0, 1)),
        ('MajorityWrong_rate', 'MajorityWrong_var', 'Majority Wrong Rate', 'Majority Decision Errors', (0, 1)),
        ('SAA_mean_%', 'SAA_var', 'SAA (%)', 'Single-Agent Accuracy', (0, 100)),
    ]

    # Create one PDF per metric
    for metric_col, metric_var_col, ylabel, metric_title, ylim in metrics:
        metric_name = metric_col.replace('_mean_%', '').replace('_rate', '').lower()
        pdf_path = output_dir / f"{graph_type}_{metric_name}_comparison.pdf"

        fig = plt.figure(figsize=(14, 5))
        fig.suptitle(f'{graph_title} — {metric_title}',
                     fontsize=14, fontweight='bold', y=0.98)

        gs = gridspec.GridSpec(1, 2, figure=fig, hspace=0.25, wspace=0.25,
                              top=0.88, bottom=0.15, left=0.08, right=0.95)

        # Trust plot (left)
        ax_trust = fig.add_subplot(gs[0, 0])
        # No-trust plot (right)
        ax_notrust = fig.add_subplot(gs[0, 1])

        plot_metric_comparison(ax_trust, ax_notrust, data_trust, data_notrust,
                              metric_col, metric_var_col, ylabel, metric_title, ylim=ylim)

        fig.savefig(pdf_path, format='pdf', bbox_inches='tight', dpi=300)
        plt.close(fig)

        print(f"[OK] Created {pdf_path}")

def main():
    parser = argparse.ArgumentParser(description='Generate S&P paper-quality trust comparison plots')
    parser.add_argument('--results-dir', type=str, default='./results',
                       help='Directory containing results_cascade_*.csv files')
    parser.add_argument('--output-dir', type=str, default='./figs/paper',
                       help='Output directory for PDF figures')
    parser.add_argument('--filter', type=str, default='10r.*selfspk',
                       help='Regex pattern to filter CSV filenames (default: 10r.*selfspk for main experiments)')
    parser.add_argument('--force', action='store_true',
                       help='Overwrite existing figures')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading CSVs from {results_dir}")
    if args.filter:
        print(f"[INFO] Applying filter: {args.filter}")
    categorized = load_and_categorize_csvs(results_dir, pattern_filter=args.filter)

    # Report what was found
    for graph_type in ['pure_star', 'complete']:
        n_trust = len(categorized[graph_type]['trust'])
        n_notrust = len(categorized[graph_type]['notrust'])
        print(f"[INFO] {graph_type}: {n_trust} trust scenarios, {n_notrust} notrust scenarios")

    # Generate PDFs
    for graph_type in ['pure_star', 'complete']:
        create_comparison_pdf(graph_type, categorized[graph_type], output_dir)

    print(f"\n[DONE] Figures saved to {output_dir}/")
    print("Generated files:")
    for pdf in output_dir.glob('*.pdf'):
        print(f"  - {pdf.name}")

if __name__ == '__main__':
    main()