"""
Fed-LCCF Local Multi-Process Simulation Orchestrator & Evaluation Package.

Exports the core orchestrator class, baselines, evaluator, and benchmark utilities.
"""

from typing import Any

_SIM_EXPORTS = {
    "LocalSimulationOrchestrator",
    "check_port_available",
    "_kill_process_tree",
    "parse_args",
    "main",
}

_EVAL_EXPORTS = {"Evaluator"}
_BASELINE_EXPORTS = {"CentralizedLCCFBaseline", "CentralizedBiasedMFBaseline"}
_BENCHMARK_EXPORTS = {"BenchmarkRunner"}

__all__ = [
    "LocalSimulationOrchestrator",
    "check_port_available",
    "_kill_process_tree",
    "parse_args",
    "main",
    "Evaluator",
    "BenchmarkRunner",
    "CentralizedLCCFBaseline",
    "CentralizedBiasedMFBaseline",
]


def __getattr__(name: str) -> Any:
    """Lazy export to prevent runpy RuntimeWarning on python -m execution."""
    if name in _SIM_EXPORTS:
        from fedlccf_prototype.orchestrator import run_simulation
        return getattr(run_simulation, name)
    if name in _EVAL_EXPORTS:
        from fedlccf_prototype.orchestrator import evaluator
        return getattr(evaluator, name)
    if name in _BASELINE_EXPORTS:
        from fedlccf_prototype.orchestrator import baselines
        return getattr(baselines, name)
    if name in _BENCHMARK_EXPORTS:
        from fedlccf_prototype.orchestrator import benchmark
        return getattr(benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
