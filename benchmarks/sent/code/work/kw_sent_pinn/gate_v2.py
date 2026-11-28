from __future__ import annotations
from sent_runtime.paths import EXTERNAL as PORTABLE_EXTERNAL
from copy import deepcopy
from pathlib import Path
import sys
EXT = Path(str(PORTABLE_EXTERNAL / 'tools'))
if str(EXT) not in sys.path:
    sys.path.insert(0, str(EXT))
from pure_gates_v23_2 import assess_candidate as assess_candidate_v1

def apply_gate_semantics_v2(original: dict, *, current_time_s: float, ramp_end_s: float) -> dict:
    gate = deepcopy(original)
    in_window = 0.0 < current_time_s <= ramp_end_s * (1.0 + 1e-12)
    cumulative_hard_pass = bool(gate.get('checks', {}).get('energy_cumulative', False))
    spike_only_failure = gate.get('reason') == 'ENERGY_SPIKE_5X'
    overridden = bool(in_window and cumulative_hard_pass and spike_only_failure)
    gate['gate_semantics_v2'] = {'startup_window': '0<t<=registered T_ramp', 'current_time_s': float(current_time_s), 'ramp_end_s': float(ramp_end_s), 'in_startup_window': in_window, 'energy_spike_5x_role': 'RECORD_ONLY' if in_window else 'ORIGINAL_HARD_GATE', 'energy_cumulative_5pct_role': 'HARD_ALWAYS', 'original_passed': bool(original.get('passed', False)), 'original_reason': original.get('reason'), 'spike_override_applied': overridden, 'future_work_or_reference_used': False}
    if overridden:
        gate['passed'] = True
        gate['reason'] = 'V4_STARTUP_ENERGY_SPIKE_RECORD_ONLY'
    return gate

def assess_candidate_v2(*args, current_time_s: float, ramp_end_s: float, **kwargs) -> dict:
    return apply_gate_semantics_v2(assess_candidate_v1(*args, **kwargs), current_time_s=current_time_s, ramp_end_s=ramp_end_s)
