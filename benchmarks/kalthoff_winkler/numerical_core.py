"""Selected KW numerical operators; not a time-zero trajectory driver."""
from direct_displacement import direct_solve
from final_a_joint import joint_final_ritz
from mainline_h_pure_subspace_solver_v2 import solve_subspace
from pure_rank_v1 import reduce_physical_basis
from pure_native_training_v23_1 import train_physical_increment, build_training_operator
from mixed_precision import train_mixed_increment
from variable_time import coefficients, displacement_system, advance_history
from spectral_history import spectral_driver
from work.v24.phase_v2 import assemble_phase_problem, solve_phase_fem
from work.kw_pinn_spectral_v1.network_full_cheby_dynamic_v1 import FullChebyNetwork, FullIncrement


def verify_operators():
    import numpy as np
    from scipy.sparse import diags
    A = diags([2., 3., 4., 5.], format="csr")
    b = np.array([0., 3., 8., 0.])
    fixed = np.array([0])
    anchor = np.zeros(4)
    B = np.array([[0.], [1.], [0.], [0.]])
    delta = np.array([0., 0., 1., 0.])
    direct = direct_solve(A, b, fixed)
    Q, _ = reduce_physical_basis(A, B, physical_spd_verified=True)
    result = solve_subspace(A, b, anchor, Q, fixed=fixed)
    joint, _, cert = joint_final_ritz(A, b, anchor, B, delta, fixed)
    np.testing.assert_allclose(result['field'], [0., 1., 0., 0.], atol=1e-12)
    np.testing.assert_allclose(joint, direct, atol=1e-12)
    co = coefficients(3., [2., 1., 0.])
    np.testing.assert_allclose(co['acceleration'], [2., -5., 4., -1.], atol=1e-12)
    np.testing.assert_allclose(co['velocity'], [1.5, -2., .5], atol=1e-12)
    print('Direct displacement, reduced Ritz, joint Ritz and Houbolt coefficient checks passed.')


if __name__ == '__main__':
    verify_operators()
