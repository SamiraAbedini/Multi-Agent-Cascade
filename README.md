# Multi-Agent Cascade

This repository contains the implementation and experiments for studying information cascades in multi-agent systems with trust dynamics.

## Repository Structure

```
.
├── cascade/                # Main Python package
│   ├── analysis/          # Analysis and visualization scripts
│   │   ├── export_belief_timeseries.py      # Export belief evolution data
│   │   ├── plot_trust_comparison_paper.py   # Generate publication-quality plots
│   │   ├── theory_empirical_validation.py   # Validate theoretical predictions
│   │   └── ...                              # Additional analysis tools
│   │
│   ├── cli/               # Command-line interface scripts
│   │   ├── run_csqa.py                      # Run CSQA experiments
│   │   ├── pretest_traits.py                # Pre-test agent traits
│   │   └── calibrate_traits.py              # Calibrate agent parameters
│   │
│   ├── core/              # Core functionality
│   │   ├── methods.py                       # LLM inference methods
│   │   ├── prompts.py                       # Prompt templates
│   │   ├── evaluate.py                      # Evaluation utilities
│   │   └── utils.py                         # Helper functions
│   │
│   └── experiments/       # Experiment orchestration
│       ├── csqa/                            # CommonsenseQA experiments
│       │   ├── agents.py                    # Agent and graph definitions
│       │   ├── runner.py                    # Experiment runner
│       │   ├── trust.py                     # Trust update mechanisms
│       │   └── logging.py                   # Logging and tracking
│       ├── config.py                        # Configuration handling
│       └── batch.py                         # Batch processing utilities
│
├── configs/               # Experiment configuration files (YAML)
│   ├── complete_runs.yaml
│   ├── star_runs.yaml
│   └── ...
│
├── scripts/               # Shell scripts for running experiments
│   ├── run_complete_trust_vs_no_trust.sh
│   ├── run_config_sweep.sh
│   ├── launch_vllm_multi_gpu.sh
│   └── ...
│
├── data/                  # Input data (datasets, questions, etc.)
├── output/                # Experiment outputs (logs, traces, etc.)
├── figs/                  # Generated figures and visualizations
└── requirements.txt       # Python dependencies
```

## Key Components

### Analysis Tools (`cascade/analysis/`)
Scripts for analyzing experimental results and generating visualizations:
- Trust dynamics analysis
- Belief evolution tracking
- Theoretical validation
- Publication-quality plotting

### Experiments (`cascade/experiments/`)
Orchestration code for running multi-agent cascade experiments:
- Agent graph construction
- Trust update mechanisms
- Experiment configuration
- MLflow integration for tracking

### Core Modules (`cascade/core/`)
Fundamental building blocks:
- LLM client management (OpenAI, vLLM)
- Prompt engineering
- Evaluation metrics
- Utility functions

### Configuration (`configs/`)
YAML files defining experiment parameters:
- Graph topologies (complete, star, tree)
- Agent counts and traits
- Trust mechanisms
- Model parameters

### Scripts (`scripts/`)
Bash scripts for launching experiments:
- Single and multi-GPU setups
- Batch processing
- Trust vs. no-trust comparisons
- Comprehensive experiment sweeps

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment variables
# Create a .env file with:
# OPENAI_API_KEY=your_key_here
# VLLM_BASE_URL=http://localhost:8000/v1  # if using vLLM
```

## Usage

```bash
# Run CSQA experiments
python -m cascade.cli.run_csqa --config configs/complete_runs.yaml

# Generate plots
python cascade/analysis/plot_trust_comparison_paper.py --results-dir ./output --output-dir ./figs

# Launch vLLM server (if using local models)
bash scripts/launch_vllm_multi_gpu.sh
```

## Data Flow

1. **Input**: Questions from datasets (in `data/`)
2. **Processing**: Multi-agent deliberation with trust updates
3. **Output**: Results, logs, and traces (in `output/`)
4. **Analysis**: Visualization and validation (in `figs/`)
5. **Tracking**: MLflow logs for experiment management

## Experiment Types

- **Trust vs. No-Trust**: Compare cascade dynamics with and without trust mechanisms
- **Graph Topology**: Test different network structures (complete, star)
- **Agent Traits**: Vary agent capabilities and biases
- **Warmup Studies**: Analyze trust calibration periods
