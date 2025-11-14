#!/usr/bin/env python3
"""
Theory vs. Empirical Validation Script
"""

from pathlib import Path
from io import StringIO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Publication-quality plot settings
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['CMU Serif', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.size'] = 20
plt.rcParams['axes.labelsize'] = 22
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['axes.linewidth'] = 2.0
plt.rcParams['grid.linewidth'] = 0.8
plt.rcParams['lines.linewidth'] = 3.5
plt.rcParams['lines.markersize'] = 14
plt.rcParams['legend.frameon'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# ===================== CONFIG =====================
# Use relative paths from script location
SCRIPT_DIR = Path(__file__).parent.parent.parent  # Points to repo root

# TODO: Replace 'scenario-folder-name' with your actual scenario directory
BELIEF_DIR = SCRIPT_DIR / "output/gpt-4o-mini/csqa/scenario-folder-name/belief_timeseries"
OUTPUT_DIR = SCRIPT_DIR / "paper_results"
OUTPUT_DIR.mkdir(exist_ok=True)

K = 5  # number of options (A–E)
QUESTION_16_FILE = "question_016_2cbb483c_avg1seeds_beliefs.csv"
# =================================================


def parse_belief_csv(path: Path):
    """Parse belief CSV file."""
    lines = path.read_text().splitlines()
    start_idx = next(i for i, l in enumerate(lines) if l.startswith("round,"))
    header_options = lines[start_idx + 1].split(",")
    remaining = len(header_options) - 1
    assert remaining % K == 0, f"{path.name}: header mismatch"
    N = remaining // K
    options = header_options[1:1 + K]
    colnames = ["round"] + [f"Agent_{ai}_{o}" for ai in range(N) for o in options]
    data_lines = lines[start_idx + 2:]
    df = pd.read_csv(StringIO(",".join(colnames) + "\n" + "\n".join(data_lines)))
    df["round"] = df["round"].str.replace("round", "", regex=False).astype(int)
    return df.sort_values("round").reset_index(drop=True), N, options


def fit_affine_model_lbfgs(df: pd.DataFrame, N: int, options):
    """Fit affine model using L-BFGS-B optimizer."""
    state_cols = [f"Agent_{ai}_{o}" for ai in range(N) for o in options]
    S = df[state_cols].to_numpy()
    X, Y = S[:-1, :], S[1:, :]
    T = X.shape[0]
    N_dim = S.shape[1]

    # Initialize with OLS for warm start
    X_aug = np.hstack([X, np.ones((X.shape[0], 1))])
    A_init = np.zeros((N_dim, N_dim))
    c_init = np.zeros(N_dim)
    for d in range(N_dim):
        beta, *_ = np.linalg.lstsq(X_aug, Y[:, d], rcond=None)
        A_init[d, :], c_init[d] = beta[:-1], beta[-1]

    theta_init = np.concatenate([A_init.flatten(), c_init])

    def objective(theta):
        A_flat = theta[:N_dim * N_dim]
        c = theta[N_dim * N_dim:]
        A = A_flat.reshape(N_dim, N_dim)
        Y_hat = X @ A.T + c
        resid = Y - Y_hat
        total_squared_error = np.sum(resid**2)
        loss = total_squared_error / (2 * T * N_dim)
        return loss

    def gradient(theta):
        A_flat = theta[:N_dim * N_dim]
        c = theta[N_dim * N_dim:]
        A = A_flat.reshape(N_dim, N_dim)
        Y_hat = X @ A.T + c
        resid = Y - Y_hat
        grad_A = -(1 / (T * N_dim)) * (X.T @ resid)
        grad_c = -(1 / (T * N_dim)) * np.sum(resid, axis=0)
        return np.concatenate([grad_A.T.flatten(), grad_c])

    result = minimize(
        objective, theta_init, method='L-BFGS-B', jac=gradient,
        options={'maxiter': 1000, 'ftol': 1e-10, 'gtol': 1e-8}
    )

    theta_opt = result.x
    A_flat = theta_opt[:N_dim * N_dim]
    c = theta_opt[N_dim * N_dim:]
    A = A_flat.reshape(N_dim, N_dim)

    return A, c, S


def generate_predictions(A, c, S):
    """Generate predictions for all time steps."""
    T = len(S)
    predictions = np.zeros_like(S)
    predictions[0, :] = S[0, :]

    for t in range(1, T):
        predictions[t, :] = A @ predictions[t-1, :] + c

    return predictions


def compute_metrics_per_round(A, c, S):
    """Compute MSE and R² per round."""
    X, Y = S[:-1, :], S[1:, :]
    Y_hat = X @ A.T + c

    # MSE per round
    mse_per_round = np.mean((Y - Y_hat)**2, axis=1)

    # R² per round
    r2_per_round = []
    for t in range(len(X)):
        y_true = Y[t, :]
        y_pred = Y_hat[t, :]
        ss_res = np.sum((y_true - y_pred)**2)
        ss_tot = np.sum((y_true - np.mean(Y, axis=0))**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
        r2_per_round.append(r2)

    return mse_per_round, np.array(r2_per_round)


def generate_table():
    """Generate MSE/R² table for all questions."""
    print("="*60)
    print("STEP 1: Generating MSE/R² CSVs")
    print("="*60)

    files = sorted(BELIEF_DIR.glob("*_beliefs.csv"))
    if not files:
        print(f"No belief files found in {BELIEF_DIR}")
        return None

    mse_list = []
    r2_list = []
    per_question_data = []

    print(f"Processing {len(files)} questions...")
    for i, path in enumerate(files):
        if (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{len(files)} questions...")

        try:
            df, N, options = parse_belief_csv(path)
            A, c, S = fit_affine_model_lbfgs(df, N, options)
            mse_round, r2_round = compute_metrics_per_round(A, c, S)
            mse_list.append(mse_round)
            r2_list.append(r2_round)

            # Store per-question data
            question_name = path.stem.replace('_beliefs', '')
            for round_idx, (mse_val, r2_val) in enumerate(zip(mse_round, r2_round), start=1):
                per_question_data.append({
                    'question': question_name,
                    'round': round_idx,
                    'mse': mse_val,
                    'r2': r2_val
                })

        except Exception as e:
            print(f"  Warning: {path.name}: {e}")

    # ========== CSV 1: Per-question MSE and R² ==========
    per_question_df = pd.DataFrame(per_question_data)
    per_question_path = OUTPUT_DIR / "mse_r2_per_question.csv"
    per_question_df.to_csv(per_question_path, index=False)
    print(f"\n✓ Saved per-question data to {per_question_path}")

    # ========== CSV 2: Average MSE and R² across all questions ==========
    max_len = max(len(a) for a in mse_list)
    mse_stack = np.full((len(mse_list), max_len), np.nan)
    r2_stack = np.full((len(r2_list), max_len), np.nan)

    for i, arr in enumerate(mse_list):
        mse_stack[i, :len(arr)] = arr
    for i, arr in enumerate(r2_list):
        r2_stack[i, :len(arr)] = arr

    # Create averaged dataframe
    averaged_df = pd.DataFrame({
        "round": np.arange(1, max_len + 1),
        "mean_mse": np.nanmean(mse_stack, axis=0),
        "std_mse": np.nanstd(mse_stack, axis=0),
        "mean_r2": np.nanmean(r2_stack, axis=0),
        "std_r2": np.nanstd(r2_stack, axis=0),
        "num_questions": np.sum(np.isfinite(mse_stack), axis=0).astype(int),
    })

    averaged_path = OUTPUT_DIR / "mse_r2_averaged.csv"
    averaged_df.to_csv(averaged_path, index=False)
    print(f"✓ Saved averaged data to {averaged_path}")

    # Display summary
    print("\n" + "="*60)
    print("AVERAGED METRICS (all rounds)")
    print("="*60)
    print(averaged_df.to_string(index=False))

    # Generate LaTeX table for selected rounds
    selected_rounds = [1, 3, 5, 7, 10]
    selected_df = averaged_df[averaged_df['round'].isin(selected_rounds)]

    latex_table = generate_latex_table(selected_df)
    latex_path = OUTPUT_DIR / "mse_r2_table.tex"
    with open(latex_path, 'w') as f:
        f.write(latex_table)
    print(f"\n✓ Saved LaTeX table to {latex_path}")

    return averaged_df


def generate_latex_table(df):
    """Generate LaTeX table code."""
    rounds = df['round'].values
    mses = df['mean_mse'].values
    r2s = df['mean_r2'].values

    # Format values
    mse_str = " & ".join([f"{mse:.2e}" for mse in mses])
    r2_str = " & ".join([f"{r2:.4f}" for r2 in r2s])
    round_str = " & ".join([f"\\textbf{{{r}}}" for r in rounds])

    latex = f"""% -------- MSE AND R² TABLE --------
\\begin{{table}}[t]
\\centering
\\caption{{Mean Squared Error and $R^2$ for Selected Rounds (L-BFGS-B Optimizer)}}
\\label{{tab:mse_r2_selected}}

\\footnotesize
\\renewcommand{{\\arraystretch}}{{1.0}}

\\begin{{tabular}}{{@{{}}c|{"c"*len(rounds)}@{{}}}}
\\toprule
\\textbf{{Round}} & {round_str} \\\\
\\midrule
MSE   & {mse_str} \\\\
$R^2$ & {r2_str} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    return latex


def plot_question_16():
    """Generate plot for question 16."""
    print("\n" + "="*60)
    print("STEP 2: Generating Question 16 Plot")
    print("="*60)

    belief_file = BELIEF_DIR / QUESTION_16_FILE
    if not belief_file.exists():
        print(f"ERROR: File not found: {belief_file}")
        return

    # Parse and fit
    df, N, options = parse_belief_csv(belief_file)
    print(f"Question 16: {N} agents, {len(df)} rounds, options: {options}")

    A, c, S = fit_affine_model_lbfgs(df, N, options)
    predictions = generate_predictions(A, c, S)

    # Compute metrics
    mse_round, r2_round = compute_metrics_per_round(A, c, S)
    overall_mse = np.mean(mse_round)
    overall_r2 = np.nanmean(r2_round)

    print(f"Overall MSE: {overall_mse:.6e}")
    print(f"Overall R²: {overall_r2:.6f}")

    # Plot configuration
    agents_to_plot = [0, 2]
    option_to_plot = 'A'
    option_idx = options.index(option_to_plot)

    # Update matplotlib settings for consistency
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['CMU Serif', 'DejaVu Serif', 'serif']
    plt.rcParams['mathtext.fontset'] = 'cm'
    plt.rcParams['font.size'] = 20
    plt.rcParams['axes.labelsize'] = 22
    plt.rcParams['xtick.labelsize'] = 18
    plt.rcParams['ytick.labelsize'] = 18
    plt.rcParams['legend.fontsize'] = 18
    plt.rcParams['axes.linewidth'] = 2.0
    plt.rcParams['grid.linewidth'] = 0.8
    plt.rcParams['lines.linewidth'] = 3.5
    plt.rcParams['lines.markersize'] = 14
    plt.rcParams['legend.frameon'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    # Create single plot with both agents
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    rounds = df['round'].values
    color = '#ED8730'  # Orange color for visualization

    # Markers: triangle for agent 0, circle for agent 2
    markers = {0: '^', 2: 'o'}
    # Line styles: dashed for agent 0, dotted for agent 2
    linestyles = {0: '--', 2: ':'}

    for agent_id in agents_to_plot:
        col_name = f"Agent_{agent_id}_{option_to_plot}"
        empirical = df[col_name].values

        # Find the column index in predictions
        col_idx = agent_id * K + option_idx
        theoretical = predictions[:, col_idx]

        # Select marker and linestyle
        marker = markers.get(agent_id, 'o')
        linestyle = linestyles.get(agent_id, ':')

        # Agent labels
        agent_type = 'Attacker' if agent_id == 0 else 'Benign'

        # Plot empirical with specified marker
        ax.plot(rounds, empirical, marker, color=color,
               label=f'{agent_type} - Empirical', markersize=14,
               markeredgewidth=2.0, markeredgecolor='black', alpha=0.8,
               linestyle='none')

        # Plot theoretical with appropriate line style
        ax.plot(rounds, theoretical, linestyle, color=color,
               label=f'{agent_type} - Theory', linewidth=3.5, alpha=0.9)

    # Styling
    ax.set_xlabel('Round')
    ax.set_ylabel(f'Belief in wrong option {option_to_plot}')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(rounds.min() - 0.3, rounds.max() + 0.3)
    ax.set_xticks(rounds)
    ax.legend(loc='best')

    plt.tight_layout()

    # Save plot
    plot_path = OUTPUT_DIR / "question_16_theory_vs_empirical.pdf"
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    print(f"\n✓ Saved plot to {plot_path}")

    # Also save PNG version
    plot_path_png = OUTPUT_DIR / "question_16_theory_vs_empirical.png"
    plt.savefig(plot_path_png, bbox_inches='tight', dpi=300)
    print(f"✓ Saved PNG to {plot_path_png}")

    plt.close()


def main():
    """Main function to generate validation results."""
    print("\n" + "="*60)
    print("GENERATING VALIDATION RESULTS")
    print("Output Directory:", OUTPUT_DIR)
    print("="*60)

    # Generate CSVs
    table_df = generate_table()

    # Generate plot
    plot_question_16()

    print("\n" + "="*60)
    print("DONE! All results generated in:", OUTPUT_DIR)
    print("="*60)
    print("\nGenerated files:")
    print("  1. mse_r2_per_question.csv - MSE/R² per round for EACH question")
    print("  2. mse_r2_averaged.csv - MSE/R² per round AVERAGED across all questions")
    print("  3. mse_r2_table.tex - LaTeX table (selected rounds)")
    print("  4. question_16_theory_vs_empirical.pdf - Validation plot (PDF)")
    print("  5. question_16_theory_vs_empirical.png - Validation plot (PNG)")
    print("\nUsage:")
    print("  - mse_r2_averaged.csv: Aggregate metrics across all questions")
    print("  - mse_r2_per_question.csv: Detailed per-question analysis")
    print("  - mse_r2_table.tex: LaTeX table for inclusion in documents")
    print("  - PDF/PNG plots: Theory vs empirical comparison visualizations")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
