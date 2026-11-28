"""Local host-memory check for the restored blockwise Ritz kernels.

This portability wrapper is not the archived Windows commit-reservation policy.
It does not modify the numerical operator, tolerances or basis.
"""
import psutil


def require_commit(stage, planned_new_bytes, inventory=None):
    available = psutil.virtual_memory().available
    planned = int(planned_new_bytes)
    if planned < 0 or planned > available:
        raise MemoryError(f"Insufficient available memory for {stage}: {planned} bytes requested")
    return {"stage": stage, "available_bytes": available, "planned_new_bytes": planned}
