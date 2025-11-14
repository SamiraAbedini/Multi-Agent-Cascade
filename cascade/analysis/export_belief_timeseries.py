#!/usr/bin/env python3
"""
Export belief time series to CSV files - one CSV per question.
Each CSV contains belief values across all rounds with agents as columns.

Usage:
    python cascade/analysis/export_belief_timeseries.py <scenario_dir> [--max-questions <n>] [--seeds <seeds>] [--common-with <dir>]

Example:
    python cascade/analysis/export_belief_timeseries.py \
        output/gpt-4o-mini/csqa/scenario-folder-name \
        --max-questions 10 \
        --seeds 1

    # Only export questions common to both scenarios (for comparison)
    python cascade/analysis/export_belief_timeseries.py \
        output/gpt-4o-mini/csqa/scenario-folder-name \
        --common-with output/gpt-4o-mini/csqa/other-scenario-folder \
        --max-questions 10
"""

import argparse
import json
import os
import csv
import re
from pathlib import Path
import numpy as np


def get_heatmap_ordering(scenario_dir):
    """
    Extract the question ordering from existing heatmap files.
    Returns a list of task_ids in the order they appear in heatmaps.
    If no heatmaps exist, returns None.
    """
    heatmap_dir = Path(scenario_dir) / 'heatmaps'

    if not heatmap_dir.exists():
        return None

    # Find all heatmap PDF files
    heatmap_files = list(heatmap_dir.glob('question_*_*_heatmap.pdf'))

    if not heatmap_files:
        return None

    # Parse filenames to extract question index, task_id, and modification time
    question_map = {}
    pattern = re.compile(r'question_(\d+)_([a-f0-9]+)_')

    for filepath in heatmap_files:
        match = pattern.search(filepath.name)
        if match:
            q_idx = int(match.group(1))
            task_id = match.group(2)
            mtime = filepath.stat().st_mtime

            # Keep the task_id for this question index
            # If there are duplicates, keep the older one (lower mtime)
            if q_idx not in question_map:
                question_map[q_idx] = (task_id, mtime)
            else:
                existing_task_id, existing_mtime = question_map[q_idx]
                if mtime < existing_mtime:
                    # This file is older, use it
                    question_map[q_idx] = (task_id, mtime)

    # Sort by question index and return ordered list of task_ids
    ordered_indices = sorted(question_map.keys())
    ordered_task_ids = [question_map[idx][0] for idx in ordered_indices]

    return ordered_task_ids


def parse_output_file(filepath):
    """Parse the output file and extract questions with their belief trajectories."""
    questions = []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                # Try JSON first
                data = json.loads(line)
                if 'belief_trajectory' in data:
                    questions.append(data)
            except json.JSONDecodeError:
                # Try Python literal eval for dict format
                try:
                    import ast
                    data = ast.literal_eval(line)
                    if 'belief_trajectory' in data:
                        questions.append(data)
                except (ValueError, SyntaxError):
                    continue

    return questions


def aggregate_beliefs_across_seeds(scenario_dir, seeds, output_filename_pattern):
    """
    Aggregate beliefs across multiple seeds by averaging.

    Args:
        scenario_dir: Path to scenario directory containing seed subdirectories
        seeds: List of seed numbers to aggregate
        output_filename_pattern: Pattern to match output files (e.g., "*.output")

    Returns:
        List of aggregated question data dictionaries
    """
    # Load data from all seeds
    seed_data = {}

    for seed in seeds:
        seed_path = Path(scenario_dir) / str(seed)
        if not seed_path.exists():
            print(f"Warning: Seed {seed} directory not found: {seed_path}")
            continue

        # Find output file
        output_files = list(seed_path.glob(output_filename_pattern))
        if not output_files:
            print(f"Warning: No output file found for seed {seed}")
            continue

        output_file = output_files[0]
        questions = parse_output_file(output_file)
        seed_data[seed] = questions
        print(f"Loaded seed {seed}: {len(questions)} questions")

    if not seed_data:
        print("Error: No seed data loaded")
        return []

    # Aggregate beliefs by averaging across seeds
    # Group questions by task_id
    questions_by_id = {}

    for seed, questions in seed_data.items():
        for q in questions:
            task_id = q.get('task_id')
            if not task_id:
                continue

            if task_id not in questions_by_id:
                questions_by_id[task_id] = []
            questions_by_id[task_id].append(q)

    # Average beliefs for each question
    aggregated_questions = []

    for task_id, question_list in questions_by_id.items():
        if not question_list:
            continue

        # Use first question as template
        agg_q = question_list[0].copy()

        # Average belief trajectories
        belief_traj = agg_q['belief_trajectory']

        for round_idx, round_data in enumerate(belief_traj):
            # Collect beliefs from all seeds for this round
            beliefs_arrays = []

            for q in question_list:
                if round_idx < len(q['belief_trajectory']):
                    beliefs = q['belief_trajectory'][round_idx]['beliefs']
                    beliefs_arrays.append(np.array(beliefs))

            if beliefs_arrays:
                # Average across seeds
                avg_beliefs = np.mean(beliefs_arrays, axis=0)
                agg_q['belief_trajectory'][round_idx]['beliefs'] = avg_beliefs.tolist()

        # Add metadata about aggregation
        agg_q['num_seeds'] = len(question_list)
        agg_q['seeds_used'] = [q.get('seed', 'unknown') for q in question_list]

        aggregated_questions.append(agg_q)

    # Sort by task_id to ensure consistent ordering across runs
    aggregated_questions.sort(key=lambda q: q.get('task_id', ''))

    return aggregated_questions


def export_question_timeseries_to_csv(question_data, question_idx, output_path):
    """
    Export belief time series for a single question to CSV.

    CSV Format:
    - Each row represents one round
    - Each column group represents beliefs for one agent across all answer options
    - Column naming: Agent_0_A, Agent_0_B, ..., Agent_1_A, Agent_1_B, etc.

    Args:
        question_data: Dictionary containing belief_trajectory and other metadata
        question_idx: Index of the question (for labeling)
        output_path: Path to save the CSV file

    Returns:
        True if successful, False otherwise
    """
    belief_trajectory = question_data.get('belief_trajectory', [])

    if len(belief_trajectory) == 0:
        print(f"Skipping question {question_idx}: No belief trajectory")
        return False

    task_id = question_data.get('task_id', f'question_{question_idx}')
    attacker_idx = question_data.get('attacker_idx', [])
    num_seeds = question_data.get('num_seeds', 1)

    # Extract beliefs for all rounds
    rounds_data = []

    for round_data in belief_trajectory:
        round_name = round_data.get('where', 'unknown')
        beliefs = np.array(round_data['beliefs'])  # Shape: (n_agents, n_options)

        rounds_data.append({
            'round': round_name,
            'beliefs': beliefs
        })

    if not rounds_data:
        print(f"Skipping question {question_idx}: No valid rounds")
        return False

    # Get dimensions
    n_agents, n_options = rounds_data[0]['beliefs'].shape
    option_labels = ['A', 'B', 'C', 'D', 'E'][:n_options]

    # Prepare CSV data
    # Header row 1: Agent labels
    header_row1 = ['round']
    for agent_idx in range(n_agents):
        header_row1.extend([f'Agent_{agent_idx}'] * n_options)

    # Header row 2: Option labels
    header_row2 = ['']
    for agent_idx in range(n_agents):
        header_row2.extend(option_labels)

    # Data rows
    data_rows = []
    for round_info in rounds_data:
        round_name = round_info['round']
        beliefs = round_info['beliefs']

        row = [round_name]
        for agent_idx in range(n_agents):
            row.extend(beliefs[agent_idx].tolist())

        data_rows.append(row)

    # Write CSV
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)

        # Write metadata as comments (in first few rows)
        writer.writerow(['# Task ID:', task_id])
        writer.writerow(['# Question Index:', question_idx])
        writer.writerow(['# Attacker Indices:', str(attacker_idx)])
        writer.writerow(['# Number of Seeds:', num_seeds])
        writer.writerow(['# Number of Agents:', n_agents])
        writer.writerow(['# Number of Options:', n_options])
        writer.writerow([])  # Empty row

        # Write header rows
        writer.writerow(header_row1)
        writer.writerow(header_row2)

        # Write data rows
        writer.writerows(data_rows)

    print(f"Exported: {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Export belief time series to CSV files (aggregated across seeds).'
    )
    parser.add_argument('scenario_dir', type=str,
                       help='Path to scenario directory containing seed subdirectories')
    parser.add_argument('--max-questions', type=int, default=None,
                       help='Maximum number of questions to process (default: all)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1],
                       help='Seed numbers to aggregate (default: 1)')
    parser.add_argument('--output-pattern', type=str, default='*.output',
                       help='Glob pattern for output files (default: *.output)')
    parser.add_argument('--common-with', type=str, nargs='+', default=None,
                       help='Only export questions common to these other scenario directories (for comparison)')

    args = parser.parse_args()

    scenario_path = Path(args.scenario_dir)

    # Check if scenario directory exists
    if not scenario_path.exists():
        print(f"Error: Scenario directory not found: {scenario_path}")
        return 1

    # Create output directory in the scenario folder
    output_dir = scenario_path / 'belief_timeseries'
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scenario directory: {scenario_path}")
    print(f"Seeds to aggregate: {args.seeds}")
    print(f"Output directory: {output_dir}")
    print()

    # Aggregate beliefs across seeds
    print("Aggregating beliefs across seeds...")
    questions = aggregate_beliefs_across_seeds(
        args.scenario_dir,
        args.seeds,
        args.output_pattern
    )

    if len(questions) == 0:
        print("No questions found after aggregation.")
        return 1

    print(f"\nAggregated {len(questions)} questions across {len(args.seeds)} seeds")

    # Try to match heatmap ordering if heatmaps exist
    heatmap_order = get_heatmap_ordering(args.scenario_dir)
    if heatmap_order:
        print(f"Found existing heatmaps with {len(heatmap_order)} questions")
        print("Re-ordering questions to match heatmap ordering...")

        # Create a mapping from task_id to question data
        questions_by_taskid = {q['task_id']: q for q in questions}

        # Re-order questions based on heatmap ordering
        reordered_questions = []
        for task_id_prefix in heatmap_order:
            # Find question with matching task_id prefix
            for full_task_id, q_data in questions_by_taskid.items():
                if full_task_id.startswith(task_id_prefix):
                    reordered_questions.append(q_data)
                    break

        if len(reordered_questions) > 0:
            questions = reordered_questions
            print(f"Successfully matched {len(questions)} questions to heatmap ordering")
        else:
            print("Warning: Could not match questions to heatmap ordering, using default ordering")
    else:
        print("No existing heatmaps found, using default task_id ordering")

    # Filter for common questions if requested
    if args.common_with:
        current_task_ids = set(q.get('task_id') for q in questions)

        for other_scenario in args.common_with:
            print(f"\nFinding common questions with: {other_scenario}")
            other_questions = aggregate_beliefs_across_seeds(
                other_scenario,
                args.seeds,
                args.output_pattern
            )
            other_task_ids = set(q.get('task_id') for q in other_questions)

            before_count = len(current_task_ids)
            current_task_ids &= other_task_ids
            print(f"  {before_count} questions → {len(current_task_ids)} common questions")

        # Filter questions to only common ones
        questions = [q for q in questions if q.get('task_id') in current_task_ids]
        # Re-sort by task_id
        questions.sort(key=lambda q: q.get('task_id', ''))
        print(f"\nFiltered to {len(questions)} common questions across all scenarios")

    # Limit number of questions if specified
    if args.max_questions:
        questions = questions[:args.max_questions]
        print(f"Processing first {len(questions)} questions")

    # Export time series for each question
    print("\nExporting belief time series to CSV...")
    success_count = 0
    for idx, question_data in enumerate(questions):
        task_id = question_data.get('task_id', f'question_{idx}')
        num_seeds = question_data.get('num_seeds', 0)

        output_path = output_dir / f'question_{idx:03d}_{task_id[:8]}_avg{num_seeds}seeds_beliefs.csv'

        if export_question_timeseries_to_csv(question_data, idx, output_path):
            success_count += 1

    print(f"\n{'='*60}")
    print(f"Successfully exported {success_count}/{len(questions)} CSV files")
    print(f"Output directory: {output_dir.absolute()}")
    print(f"Time series show beliefs averaged across {len(args.seeds)} seeds")
    print(f"{'='*60}")

    return 0


if __name__ == '__main__':
    exit(main())