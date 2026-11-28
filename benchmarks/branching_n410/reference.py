from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'v11_1'))
from production_v8.energy import value,head_solve,free_basis
from production_v8.training import EnergyTrainer
from production_v8.solver import assemble,representation
from production_v8.state import advance,predictor,verify_commit
from production_v8.n410_cheby.module_registry import N410Modules
from block_training import run_blocks
from neural_union_step import solve_union
from production_v8.angular import enable as enable_angular_features
from production_v8.reanchor import move_to_own_front
from arm_multiscale_support import configure as _configure
def configure_arm_supports(model,weights):
    return _configure(model,weights,'N2')
if __name__=='__main__':
    raise SystemExit('Numerical source reference only: the archived branching route requires an evolved state; no verified t=0 initializer is available.')
