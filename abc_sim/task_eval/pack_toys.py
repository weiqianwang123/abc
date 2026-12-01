"""Pack-toys evaluator (DATAFARM's task, arXiv 2609.12316, added for CDG):
the banana off the tray, resting on the table, and both plush toys on the
tray. The reward is the share of the three placements met."""

from __future__ import annotations

import mujoco
import numpy as np

from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_eval.bottles import _quat_to_rotmat_batch
from abc_sim.task_specs import SimTaskSpec

TRAY_HALF = np.array([0.175, 0.119])  # the tray's footprint, its body frame (m)
TRAY_HEIGHT = 0.037  # its rim above its floor
ON_TRAY_MARGIN = 0.01  # a toy's centre this far inside the footprint, at least
TABLE_Z = 0.75  # the table's top
ON_TABLE = 0.06  # an object's centre at most this high above the table, resting on it
TOYS = ("bear", "elephant")


class PackToysEvaluator:
    """Success when the banana lies on the table off the tray and both toys lie
    on the tray."""

    def __init__(self, *, model: mujoco.MjModel, spec: SimTaskSpec) -> None:
        self.model = model
        self.spec = spec
        self._tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tray")
        if self._tray < 0:
            raise ValueError("Body 'tray' not found in model")
        self._addr = {
            name: self._qpos_addr(model, f"{name}_joint") for name in ("banana", *TOYS)
        }
        self.reset(nworld=1)

    def reset(self, *, nworld: int = 1) -> None:
        self._nworld = int(nworld)

    @staticmethod
    def _qpos_addr(model: mujoco.MjModel, joint: str) -> int:
        found = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if found < 0 or model.jnt_type[found] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Free joint {joint!r} not found in model")
        return int(model.jnt_qposadr[found])

    def _in_tray(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Whether each position lies over the tray's footprint (shrunk by the
        margin), and its height over the tray's floor."""
        centre = np.asarray(self.model.body_pos[self._tray], dtype=np.float32)
        rot = _quat_to_rotmat_batch(
            np.asarray(self.model.body_quat[self._tray], dtype=np.float32)[None]
        )[0]
        local = (pos - centre[None]) @ rot
        inside = np.all(np.abs(local[:, :2]) <= TRAY_HALF[None] - ON_TRAY_MARGIN, axis=1)
        return inside, local[:, 2]

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        qpos_batch = np.asarray(qpos_batch, dtype=np.float32)
        if qpos_batch.ndim != 2 or qpos_batch.shape[1] != self.model.nq:
            raise ValueError(
                f"Expected qpos batch shape (B, {self.model.nq}), got {qpos_batch.shape}"
            )
        if qpos_batch.shape[0] != self._nworld:
            self.reset(nworld=qpos_batch.shape[0])
        pos = {n: qpos_batch[:, a : a + 3] for n, a in self._addr.items()}
        over, _ = self._in_tray(pos["banana"])
        banana_off = ~over & (pos["banana"][:, 2] <= TABLE_Z + ON_TABLE)
        placed = {"banana_off_tray": banana_off}
        for toy in TOYS:
            inside, height = self._in_tray(pos[toy])
            placed[f"{toy}_on_tray"] = inside & (height <= TRAY_HEIGHT + ON_TABLE)
        met = np.stack(list(placed.values()), axis=1)
        success = np.all(met, axis=1)
        reward = met.mean(axis=1).astype(np.float32)
        metrics = {k: v.astype(bool) for k, v in placed.items()}
        metrics.update({f"{n}_pos": p.astype(np.float32) for n, p in pos.items()})
        return TaskEvalResult(reward=reward, success=success, metrics=metrics)


__all__ = ["PackToysEvaluator"]
