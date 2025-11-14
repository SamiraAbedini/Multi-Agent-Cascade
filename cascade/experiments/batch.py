"""
Batch execution helpers for Cascade experiments.
"""

from __future__ import annotations

import argparse
from typing import Dict, Iterable, Mapping, Optional

from .csqa_runner import build_parser, run_from_namespace


def _collect_defaults(parser: argparse.ArgumentParser) -> Dict[str, object]:
    defaults: Dict[str, object] = {}
    for action in parser._actions:
        if not action.dest or action.dest == argparse.SUPPRESS:
            continue
        defaults[action.dest] = action.default
    return defaults


def _materialize_namespace(
    base_values: Mapping[str, object],
    config: Mapping[str, object],
    overrides: Optional[Mapping[str, object]] = None,
) -> argparse.Namespace:
    merged: Dict[str, object] = dict(base_values)
    merged.update(config)
    if overrides:
        merged.update(overrides)
    return argparse.Namespace(**merged)


def run_configs(
    configs: Iterable[Mapping[str, object]],
    *,
    overrides: Optional[Mapping[str, object]] = None,
    parser: Optional[argparse.ArgumentParser] = None,
) -> None:
    """
    Execute a sequence of run configurations.

    Args:
        configs: Iterable of dictionaries matching the CLI argument names.
        overrides: Optional mapping applied on top of every configuration.
        parser: Optional custom parser; defaults to the CSQA parser.
    """
    parser = parser or build_parser()
    defaults = _collect_defaults(parser)

    for config in configs:
        namespace = _materialize_namespace(defaults, config, overrides)
        run_from_namespace(namespace)
