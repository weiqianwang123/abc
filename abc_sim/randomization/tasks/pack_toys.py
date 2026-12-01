"""Pack toys (DATAFARM's task, arXiv 2609.12316, added for CDG): the banana
lies on the tray along its length, the two plush toys on the table either side
of it; the tray stays where it is."""

from __future__ import annotations

import numpy as np

from ..core import PerturbRange, SceneRandomizer


class PackToysRandomizer(SceneRandomizer):
    min_clearance_m = 0.05
    perturbations = [
        # The banana stays on the tray (35 x 24 cm): along its length, turned at
        # most ~30 degrees off it.
        PerturbRange("banana_joint", delta_x=(-0.05, 0.05), delta_y=(-0.025, 0.025),
                     delta_yaw=(-0.5, 0.5)),
        # The toys anywhere on the table beside the tray on their side, any turn;
        # at least ~22 cm in front of the arms' bases (x 0.47 on): nearer, a
        # grasp from above folds the arm past its reach.
        PerturbRange("bear_joint", delta_x=(-0.03, 0.09), delta_y=(-0.03, 0.05),
                     delta_yaw=(-np.pi, np.pi)),
        PerturbRange("elephant_joint", delta_x=(-0.03, 0.09), delta_y=(-0.05, 0.03),
                     delta_yaw=(-np.pi, np.pi)),
    ]


__all__ = ["PackToysRandomizer"]
