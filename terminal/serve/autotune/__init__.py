"""PolyStrata hardware-adaptive Auto-Tuner v2 (`terminal/serve/autotune`).

Zero third-party dependencies, Python 3.9+ compatible, dual-track (`best_lossless` + `best_max_speed`)
with strict quality boundaries and automatic verified-profile consumption on server startup.
"""
from __future__ import annotations

from serve.autotune.probe import (
    AmbientMonitor,
    AmbientSummary,
    GpuInfo,
    HardwareProbe,
    hardware_fingerprint,
    probe_hardware,
)
from serve.autotune.planner import Candidate, plan_candidates, synthesize_joint_candidates
from serve.autotune.runner import RunMetrics, evaluate_output_quality
from serve.autotune.search import SearchReport, TrackSummary, run_search
from serve.autotune.store import (
    DEFAULT_PROFILE_PATH,
    SCHEMA_VERSION,
    ProfileStore,
    apply_profile_to_config,
    discover_companion_assets,
    discover_installed_config,
    effective_profile_env,
    select_profile_track,
)

__all__ = [
    "AmbientMonitor",
    "AmbientSummary",
    "Candidate",
    "DEFAULT_PROFILE_PATH",
    "GpuInfo",
    "HardwareProbe",
    "ProfileStore",
    "RunMetrics",
    "SCHEMA_VERSION",
    "SearchReport",
    "TrackSummary",
    "apply_profile_to_config",
    "discover_companion_assets",
    "discover_installed_config",
    "effective_profile_env",
    "evaluate_output_quality",
    "hardware_fingerprint",
    "plan_candidates",
    "probe_hardware",
    "run_search",
    "select_profile_track",
    "synthesize_joint_candidates",
]
