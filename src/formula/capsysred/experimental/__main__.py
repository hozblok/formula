"""CLI: python3 -m formula.capsysred.experimental, the CLI of formula.capsysred
with the experimental stages."""

import sys

from ..__main__ import main
from .simulation import ExperimentalSimulation

STAGES_HELP = ("which stages to run, e.g. schematic,2,3 (3 requires 2, which is added automatically); "
               "16: wave estimator; "
               "17: experimental archive phase checks or canonical coherence map; "
               "18: experimental archive contour coherence map; "
               "20: wave packet along one circular bore (return fidelity, carpets, far field)")

if __name__ == "__main__":
    sys.exit(main(sim_class=ExperimentalSimulation,
                  prog="python3 -m formula.capsysred.experimental", stages_help=STAGES_HELP))
