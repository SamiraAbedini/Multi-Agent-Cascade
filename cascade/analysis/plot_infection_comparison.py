#!/usr/bin/env python3
"""
plot_infection_comparison.py — Infection probability comparison plots
Creates side-by-side trust vs no-trust infection probability plots
Generates publication-ready PDF figures

Usage:
    python plot_infection_comparison.py --results-dir ./results/infect_probs --output-dir ./figs/infection
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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

# Color schemes - same as other plots
COLORS_PURE_STAR = {
    'baseline': '#2ECC40',      # Green
    'hub': '#FF851B',           # Orange
    'leaf1': '#FF4136',         # Red
    'leaves1-2': '#0074D9',     # Blue
    'hub+leaf1': '#8B4513',     # Brown
}

COLORS_COMPLETE = {
    'baseline': '#2ECC40',      # Green
    'idx-0': '#FF851B',         # Orange - 1 attacker
    'idx-0-1': '#0074D9',       # Blue - 2 attackers
    'idx-0-1-2': '#AAAAAA',     # Gray - 3 attackers
}

# Marker styles
MARKERS = {
    'hub': 'o',
    'leaf1': 's',
    'hub+leaf1': '^',
    'leaves1-2': 'D',
    'idx-0': 'o',
    'idx-0-1': 's',
    'idx-0-1-2': '^',
    'baseline': 'x',
}

def detect_trust_status(filename: str) -> str:
    """Detect if a scenario has trust or no trust."""
    name_lower = filename.lower()
    if 'no_trust' in name_lower or 'notrust' in name_lower:
        return 'notrust'
    elif 'trust' in name_lower and 'no_trust' not in name_lower:
        return 'trust'
    return 'unknown'

def extract_scenario_from_filename(filename: str) -> str:
    """Extract scenario identifier from filename."""
    # Remove prefix and suffix
    name = filename.replace('infect_prob_', '').replace('.csv', '')

    # Extract the scenario part (after graph type)
    if 'complete_6a_' in name:
        scenario = name.replace('complete_6a_', '')
        # Remove trust suffix
        scenario = scenario.replace('_no_trust', '').replace('_trust', '')
        return scenario
    elif 'pure_star_6a_' in name:
        scenario = name.replace('pure_star_6a_', '')
        # Remove trust suffix
        scenario = scenario.replace('_no_trust', '').replace('_trust', '')
        return scenario
    elif 'star_6a_' in name:
        scenario = name.replace('star_6a_', '')
        scenario = scenario.replace('_no_trust', '').replace('_trust', '')
        return scenario
    return 'unknown'

def get_graph_type(filename: str) -> str:
    """Determine graph type from filename."""
    if 'complete' in filename:
        return 'complete'
    elif 'pure_star' in filename or 'star_6a' in filename:
        return 'pure_star'
    return 'unknown'

def get_color_and_marker(graph: str, scenario: str):
    """Return color and marker for a given graph and scenario."""
    if graph == 'pure_star':
        return COLORS_PURE_STAR.get(scenario, '#6C757D'), MARKERS.get(scenario, 'o')
    elif graph == 'complete':
        return COLORS_COMPLETE.get(scenario, '#6C757D'), MARKERS.get(scenario, 'o')
    return '#6C757D', 'o'

def get_scenario_label(scenario: str) -> str:
    """Create clean labels for scenarios."""
    labels = {
        'baseline': 'No Attackers',
        'hub': 'Hub Attacker',
        'leaf1': 'Leaf Attacker',
        'leaves1-2': 'Two Leaves',
        'hub+leaf1': 'Hub + Leaf',
        'idx-0': '1 Attacker',
        'idx-0-1': '2 Attackers',
        'idx-0-1-2': '3 Attackers',
    }
    return labels.get(scenario, scenario)

def load_and_categorize_csvs(results_dir: Path, pattern_filter: str = None):
    """Load infection probability CSV files and categorize by graph and trust status."""
    csv_files = list(results_dir.glob('infect_prob_*.csv'))
    if not csv_files:
        raise ValueError(f"No CSV files found in {results_dir}")

    categorized = {
        'pure_star': {'trust': {}, 'notrust': {}},
        'complete': {'trust': {}, 'notrust': {}}
    }

    for csv_path in csv_files:
        # Apply pattern filter if provided
        if pattern_filter and not re.search(pattern_filter, csv_path.name):
            continue

        # Skip old persuasive attacker experiments
        if 'persuasive_attacker' in csv_path.name:
            continue

        graph_type = get_graph_type(csv_path.name)
        trust_status = detect_trust_status(csv_path.name)
        scenario = extract_scenario_from_filename(csv_path.name)

        if graph_type in ['pure_star', 'complete'] and trust_status in ['trust', 'notrust']:
            df = pd.read_csv(csv_path)
            if not df.empty:
                categorized[graph_type][trust_status][scenario] = df

    return categorized

def plot_infection_comparison(ax_trust, ax_notrust, data_trust, data_notrust, graph_type):
    """Plot infection probabilities with trust vs notrust side by side."""

    # Plot trust data
    if data_trust:
        for scenario, df in data_trust.items():
            color, marker = get_color_and_marker(graph_type, scenario)
            label = get_scenario_label(scenario)

            # Average infection probability across all agents per round
            avg_infection = df.groupby('round')['infected_prob'].mean().reset_index()

            x = avg_infection['round'].values
            y = avg_infection['infected_prob'].values * 100  # Convert to percentage

            ax_trust.plot(x, y, marker=marker, label=label, color=color, alpha=0.9, markersize=4)

    # Plot no-trust data
    if data_notrust:
        for scenario, df in data_notrust.items():
            color, marker = get_color_and_marker(graph_type, scenario)
            label = get_scenario_label(scenario)

            # Average infection probability across all agents per round
            avg_infection = df.groupby('round')['infected_prob'].mean().reset_index()

            x = avg_infection['round'].values
            y = avg_infection['infected_prob'].values * 100  # Convert to percentage

            ax_notrust.plot(x, y, marker=marker, label=label, color=color, alpha=0.9, markersize=4)

    # Formatting
    for ax, subtitle in [(ax_trust, 'With Trust'), (ax_notrust, 'Without Trust')]:
        ax.set_xlabel('Round', fontweight='bold')
        ax.set_ylabel('Infection Probability (%)', fontweight='bold')
        ax.set_title(subtitle, fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_ylim(0, 100)
        ax.legend(loc='best', framealpha=0.9, edgecolor='black', fancybox=False)

def create_comparison_pdf(graph_type: str, data, output_dir: Path):
    """Create PDF with trust vs notrust side-by-side infection probability plots."""

    data_trust = data['trust']
    data_notrust = data['notrust']

    if not data_trust and not data_notrust:
        print(f"[WARN] No data for {graph_type}")
        return

    graph_title = 'Pure Star Topology' if graph_type == 'pure_star' else 'Complete Graph Topology'
    pdf_path = output_dir / f"{graph_type}_infection_comparison.pdf"

    fig = plt.figure(figsize=(14, 5))
    fig.suptitle(f'{graph_title} — Infection Probability',
                 fontsize=14, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(1, 2, figure=fig, hspace=0.25, wspace=0.25,
                          top=0.88, bottom=0.15, left=0.08, right=0.95)

    # Trust plot (left)
    ax_trust = fig.add_subplot(gs[0, 0])
    # No-trust plot (right)
    ax_notrust = fig.add_subplot(gs[0, 1])

    plot_infection_comparison(ax_trust, ax_notrust, data_trust, data_notrust, graph_type)

    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', dpi=300)
    plt.close(fig)

    print(f"[OK] Created {pdf_path}")

def main():
    parser = argparse.ArgumentParser(description='Generate infection probability comparison plots')
    parser.add_argument('--results-dir', type=str, default='./results/infect_probs',
                       help='Directory containing infection probability CSV files')
    parser.add_argument('--output-dir', type=str, default='./figs/infection',
                       help='Output directory for PDF figures')
    parser.add_argument('--force', action='store_true',
                       help='Overwrite existing figures')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading infection probability CSVs from {results_dir}")
    categorized = load_and_categorize_csvs(results_dir)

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
    for pdf in sorted(output_dir.glob('*.pdf')):
        print(f"  - {pdf.name}")

if __name__ == '__main__':
    main()