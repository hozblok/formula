"""CLI: python3 -m formula.capsysred.experimental, the CLI of formula.capsysred
with the experimental stages."""

import sys

from ..__main__ import main
from .simulation import ExperimentalSimulation

STAGES_HELP = ("which stages to run, e.g. 1,2,3 (default: 1, 2+3 for a free scene, "
               "14 for a capillary scene; 3 requires 2, which is added automatically)")

if __name__ == "__main__":
    sys.exit(main(sim_class=ExperimentalSimulation,
                  prog="python3 -m formula.capsysred.experimental", stages_help=STAGES_HELP))
