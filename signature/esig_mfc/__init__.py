"""Signature moment matching as a mean-field control problem: dual optimisation over the cone B ∩ T^N.

See ``spec/esig_mfc_spec.md``, ``doc/expected_signature_matching.md`` and the draft
``doc/sig-moment-matching.pdf``. Requires ``jax_enable_x64=True``.
"""
from .esig_mfc import (
    path_signatures, prepend_start, brownian_paths, target_paths, expected_signature, word_weights,
    ConeSpec, make_b_cone, make_free_cone, project, in_cone,
    Tilt, DualProblem,
    DualResult, optimize_dual, continuation,
    control_tensor, optimal_policy, rollout, rollout_from, resample,
    effective_time, efm_increments, efm_signatures, discount_factors, prepend_signature, ergodic_mean,
    efm_level1, expected_brownian_efm_signature,
)
from . import vol_model

__all__ = [
    "effective_time", "efm_increments", "efm_signatures", "discount_factors", "prepend_signature",
    "ergodic_mean", "efm_level1", "expected_brownian_efm_signature",
    "path_signatures", "prepend_start", "brownian_paths", "target_paths", "expected_signature", "word_weights",
    "ConeSpec", "make_b_cone", "make_free_cone", "project", "in_cone",
    "Tilt", "DualProblem",
    "DualResult", "optimize_dual", "continuation",
    "control_tensor", "optimal_policy", "rollout", "rollout_from", "resample",
    "vol_model",
]
