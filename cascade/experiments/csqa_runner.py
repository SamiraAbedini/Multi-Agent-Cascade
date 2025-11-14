"""
Backward-compatible shim around the modular CSQA experiment components.

The original `csqa_runner` module became unwieldy. Its functionality now lives in
`cascade.experiments.csqa`. Existing imports keep working by re-exporting the public
API from that package.
"""

from .csqa import (
    Agent,
    AgentGraph,
    RunRecorder,
    build_agent_system_prompts,
    build_output_filename,
    build_parser,
    build_tasks_for_item,
    compute_accuracy,
    load_trust_matrix,
    log_mlflow_metrics_per_item,
    parse_args,
    process_item_and_update_trust,
    run_dataset,
    run_from_namespace,
    speaker_vector_to_matrix,
    build_speaker_trust,
)

__all__ = [
    "Agent",
    "AgentGraph",
    "RunRecorder",
    "build_agent_system_prompts",
    "build_output_filename",
    "build_parser",
    "build_tasks_for_item",
    "compute_accuracy",
    "load_trust_matrix",
    "log_mlflow_metrics_per_item",
    "parse_args",
    "process_item_and_update_trust",
    "run_dataset",
    "run_from_namespace",
    "speaker_vector_to_matrix",
    "build_speaker_trust",
]
