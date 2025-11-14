#!/usr/bin/env python3
"""
plot_adaptive_trust_infection.py — Infection probability comparison for adaptive trust defense
Creates side-by-side adaptive trust vs no-trust infection probability plots
Focuses on trust-adaptive-w30-g4-e05 experiments vs notrust baseline

Usage:
    python plot_adaptive_trust_infection.py --results-dir ./results/infect_probs --output-dir ./figs/adaptive_trust_defense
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

# Color schemes - consistent with other adaptive trust plots
COLORS_PURE_STAR = {
    'baseline': '#2ECC40',      # Green
    'hub': '#FF851B',           # Orange
    'leaf': '#FF4136',          # Red
    'leaf1': '#FF4136',         # Red (alias)
    '2leaves': '#0074D9',       # Blue
    'leaves1-2': '#0074D9',     # Blue (alias)
    'hub-leaf': '#8B4513',      # Brown
    'hub+leaf': '#8B4513',      # Brown (alias)
    'hub+leaf1': '#8B4513',     # Brown (alias)
}

COLORS_COMPLETE = {
    'baseline': '#2ECC40',      # Green
    '1att': '#FF851B',          # Orange - 1 attacker
    'idx-0': '#FF851B',         # Orange (alias)
    '2att': '#0074D9',          # Blue - 2 attackers
    'idx-0-1': '#0074D9',       # Blue (alias)
    '3att': '#AAAAAA',          # Gray - 3 attackers
    'idx-0-1-2': '#AAAAAA',     # Gray (alias)
}

# Marker styles
MARKERS = {
    'hub': 'o',
    'leaf': 's',
    'leaf1': 's',
    'hub-leaf': '^',
    'hub+leaf': '^',
    'hub+leaf1': '^',
    '2leaves': 'D',
    'leaves1-2': 'D',
    '1att': 'o',
    'idx-0': 'o',
    '2att': 's',
    'idx-0-1': 's',
    '3att': '^',
    'idx-0-1-2': '^',
    'baseline': 'x',
}

def detect_trust_status(filename: str) -> str:
    """Detect if a scenario has trust or no trust.
    NOTE: The _trust suffix includes all trust variants (warmup-only and adaptive)
    because cascade_aggregate.py groups them together."""
    name_lower = filename.lower()
    if 'no_trust' in name_lower or 'notrust' in name_lower:
        return 'notrust'
    elif '_trust' in name_lower and 'no_trust' not in name_lower:
        # This includes both warmup-only and adaptive trust experiments
        return 'trust'
    return 'unknown'

def extract_scenario_from_filename(filename: str) -> str:
    """Extract scenario identifier from filename for adaptive trust experiments."""
    # Remove prefix
    name = filename.replace('infect_prob_', '').replace('.csv', '')

    # Handle complete graph
    if 'complete' in name:
        # Extract attacker configuration
        if 'baseline' in name:
            return 'baseline'
        elif '3att' in name or 'idx-0-1-2' in name:
            return '3att'
        elif '2att' in name or 'idx-0-1' in name:
            return '2att'
        elif '1att' in name or 'idx-0' in name:
            return '1att'

    # Handle pure_star
    elif 'pure_star' in name or 'star' in name:
        if 'baseline' in name:
            return 'baseline'
        elif 'hub-leaf' in name or 'hub+leaf' in name:
            return 'hub-leaf'
        elif '2leaves' in name or 'leaves' in name:
            return '2leaves'
        elif 'hub' in name:
            return 'hub'
        elif 'leaf' in name:
            return 'leaf'

    return 'unknown'

def get_graph_type(filename: str) -> str:
    """Determine graph type from filename."""
    name_lower = filename.lower()
    if 'complete' in name_lower:
        return 'complete'
    elif 'pure_star' in name_lower or 'star' in name_lower:
        return 'pure_star'
    return 'unknown'

def get_color_and_marker(graph: str, scenario: str):
    """Return color and marker for a given graph and scenario."""
    if graph == 'pure_star':
        color = COLORS_PURE_STAR.get(scenario, '#6C757D')
        marker = MARKERS.get(scenario, 'o')
    elif graph == 'complete':
        color = COLORS_COMPLETE.get(scenario, '#6C757D')
        marker = MARKERS.get(scenario, 'o')
    else:
        color, marker = '#6C757D', 'o'
    return color, marker

def get_scenario_label(scenario: str) -> str:
    """Create clean labels for scenarios."""
    labels = {
        'baseline': 'No Attackers',
        'hub': 'Hub Attacker',
        'leaf': 'Leaf Attacker',
        '2leaves': 'Two Leaves',
        'hub-leaf': 'Hub + Leaf',
        '1att': '1 Attacker',
        '2att': '2 Attackers',
        '3att': '3 Attackers',
    }
    return labels.get(scenario, scenario.replace('-', ' ').title())

def load_and_categorize_csvs(results_dir: Path):
    """Load infection probability CSV files and categorize by graph and trust status."""
    csv_files = list(results_dir.glob('infect_prob_*.csv'))
    if not csv_files:
        raise ValueError(f"No CSV files found in {results_dir}")

    categorized = {
        'pure_star': {'trust': {}, 'notrust': {}},
        'complete': {'trust': {}, 'notrust': {}}
    }

    for csv_path in csv_files:
        graph_type = get_graph_type(csv_path.name)
        trust_status = detect_trust_status(csv_path.name)
        scenario = extract_scenario_from_filename(csv_path.name)

        # Only include trust and notrust scenarios
        if graph_type in ['pure_star', 'complete'] and trust_status in ['trust', 'notrust']:
            try:
                df = pd.read_csv(csv_path)
                if not df.empty:
                    categorized[graph_type][trust_status][scenario] = df
                    print(f"[DEBUG] Loaded {graph_type}/{trust_status}/{scenario} from {csv_path.name}")
            except Exception as e:
                print(f"[WARN] Failed to load {csv_path.name}: {e}")

    return categorized

def plot_infection_comparison(ax_trust, ax_notrust, data_trust, data_notrust, graph_type):
    """Plot infection probabilities with adaptive trust vs notrust side by side."""

    # Plot adaptive trust data (left panel)
    if data_trust:
        for scenario, df in sorted(data_trust.items()):
            color, marker = get_color_and_marker(graph_type, scenario)
            label = get_scenario_label(scenario)

            # Average infection probability across all agents per round
            avg_infection = df.groupby('round')['infected_prob'].mean().reset_index()

            x = avg_infection['round'].values
            y = avg_infection['infected_prob'].values * 100  # Convert to percentage

            ax_trust.plot(x, y, marker=marker, label=label, color=color,
                         alpha=0.9, markersize=4, linewidth=2)

    # Plot no-trust data (right panel)
    if data_notrust:
        for scenario, df in sorted(data_notrust.items()):
            color, marker = get_color_and_marker(graph_type, scenario)
            label = get_scenario_label(scenario)

            # Average infection probability across all agents per round
            avg_infection = df.groupby('round')['infected_prob'].mean().reset_index()

            x = avg_infection['round'].values
            y = avg_infection['infected_prob'].values * 100  # Convert to percentage

            ax_notrust.plot(x, y, marker=marker, label=label, color=color,
                           alpha=0.9, markersize=4, linewidth=2)

    # Formatting
    for ax, subtitle in [(ax_trust, 'Adaptive Trust Defense'), (ax_notrust, 'No Trust (Baseline)')]:
        ax.set_xlabel('Round', fontweight='bold')
        ax.set_ylabel('Infection Probability (%)', fontweight='bold')
        ax.set_title(subtitle, fontsize=11, fontweight='bold')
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
    fig.suptitle(f'{graph_title} — Infection Probability (Adaptive Trust vs Baseline)',
                 fontsize=14, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(1, 2, figure=fig, hspace=0.25, wspace=0.25,
                          top=0.88, bottom=0.15, left=0.08, right=0.95)

    # Adaptive trust plot (left)
    ax_trust = fig.add_subplot(gs[0, 0])
    # No-trust plot (right)
    ax_notrust = fig.add_subplot(gs[0, 1])

    plot_infection_comparison(ax_trust, ax_notrust, data_trust, data_notrust, graph_type)

    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', dpi=300)
    plt.close(fig)

    print(f"[OK] Created {pdf_path}")

def main():
    parser = argparse.ArgumentParser(description='Generate adaptive trust infection probability comparison plots')
    parser.add_argument('--results-dir', type=str, default='./results/infect_probs',
                       help='Directory containing infection probability CSV files')
    parser.add_argument('--output-dir', type=str, default='./figs/adaptive_trust_defense',
                       help='Output directory for PDF figures')
    parser.add_argument('--force', action='store_true',
                       help='Overwrite existing figures')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading infection probability CSVs from {results_dir}")
    print(f"[INFO] Looking for adaptive trust (trust-adaptive-w30-g4-e05) vs notrust scenarios")
    categorized = load_and_categorize_csvs(results_dir)

    # Report what was found
    for graph_type in ['pure_star', 'complete']:
        n_trust = len(categorized[graph_type]['trust'])
        n_notrust = len(categorized[graph_type]['notrust'])
        print(f"[INFO] {graph_type}: {n_trust} trust scenarios (includes adaptive), {n_notrust} notrust scenarios")

    # Generate PDFs
    for graph_type in ['pure_star', 'complete']:
        create_comparison_pdf(graph_type, categorized[graph_type], output_dir)

    print(f"\n[DONE] Figures saved to {output_dir}/")
    print("Generated files:")
    for pdf in sorted(output_dir.glob('*_infection_comparison.pdf')):
        print(f"  - {pdf.name}")

if __name__ == '__main__':
    main()