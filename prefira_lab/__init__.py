"""prefira-lab: historical prescaling for subspace optimization."""

from .core import (FullAdam, QuadraticProblem, SubspaceAdam,
                   ZeroScalingProblem, alignment_decomposition,
                   coupling_expectations, make_optimizer,
                   matrix_coupling_expectations, run_coupling,
                   run_quadratic, run_zero_scaling, stale_momentum_q,
                   top_svd_basis, transport_alignment)

__version__ = "0.1.0"
__all__ = ["FullAdam", "QuadraticProblem", "SubspaceAdam",
           "ZeroScalingProblem", "alignment_decomposition",
           "coupling_expectations", "make_optimizer",
           "matrix_coupling_expectations", "run_coupling", "run_quadratic",
           "run_zero_scaling", "stale_momentum_q", "top_svd_basis",
           "transport_alignment"]
