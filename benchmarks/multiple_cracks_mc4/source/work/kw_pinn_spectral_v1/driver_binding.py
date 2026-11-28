from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from work.kw_direction_r3.drivers import resolve_driver


SPEC = resolve_driver("M1")
MODEL_ID = SPEC.model_id
H_DEFINITION_ID = SPEC.h_definition_id


def spectral_drive(points, triangles, displacement, lame_lambda, lame_mu):
    return SPEC.function(points, triangles, displacement, lame_lambda, lame_mu)


def array_digest(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def binding_record(points, triangles, displacement, lame_lambda, lame_mu):
    drive = spectral_drive(points, triangles, displacement, lame_lambda, lame_mu)
    return {
        "model_id": MODEL_ID,
        "h_definition_id": H_DEFINITION_ID,
        "formula_id": SPEC.formula_id,
        "regularization": SPEC.regularization,
        "drive_sha256": array_digest(drive),
        "drive_shape": list(drive.shape),
        "drive_min": float(np.min(drive, initial=0.0)),
        "drive_max": float(np.max(drive, initial=0.0)),
    }


def assert_adoption(path: Path):
    adoption = json.loads(Path(path).read_text(encoding="utf-8"))
    if adoption.get("decision") != "ADOPTED_FOR_KW_NEURAL_FROM_T0_VALIDATION":
        raise ValueError("MODEL_NOT_ADOPTED")
    if adoption.get("model_id") != MODEL_ID:
        raise ValueError("ADOPTION_MODEL_ID_MISMATCH")
    if float(adoption.get("dt_s")) != 5e-8:
        raise ValueError("ADOPTION_DT_MISMATCH")
    return adoption
