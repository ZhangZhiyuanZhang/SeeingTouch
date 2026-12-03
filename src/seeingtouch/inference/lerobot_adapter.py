"""Minimal, safety-first bridge between a SeeingTouch checkpoint and a LeRobot `Robot` (pinned upstream LeRobot).

What this is: observation dict (two RGB cameras + 7 joint positions, LeRobot `Robot.get_observation()` conventions)
-> ResNetFMRuntime (identical preprocessing to training) -> 50-step action chunk, first 30 executed at 30 Hz ->
SafetyFilter -> `Robot.send_action()` joint-position targets.

What this is NOT: the controller used for the paper's real-robot evaluation. The paper ran the policy through a
robot-specific 250 Hz MIT impedance bridge with protective HOLD/return logic for the reBot B601 arm, which is not part of
this release (it depends on modified LeRobot rollout modules and a vendor robot plugin). This adapter has only been
exercised with mock robots; validate it on your hardware with conservative limits before any use.

Nothing here connects to, enables or moves hardware unless `run_episode(..., allow_hardware=True)` is called with a
real robot object; the tests use mocks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")


@dataclass
class SafetyFilter:
    """Rejects non-finite actions, clamps each joint to [lower, upper] and limits the per-step change."""
    lower: np.ndarray                     # per-joint lower limit (same units as the dataset state/action)
    upper: np.ndarray
    max_step: np.ndarray                  # per-joint maximum change between consecutive commands
    last: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        self.lower, self.upper, self.max_step = (np.asarray(x, np.float32).reshape(7) for x in (self.lower, self.upper, self.max_step))
        if not (np.all(self.lower < self.upper) and np.all(self.max_step > 0)):
            raise ValueError("invalid safety limits")

    def reset(self, current: np.ndarray):
        self.last = np.asarray(current, np.float32).reshape(7).copy()

    def __call__(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, np.float32).reshape(7)
        if not np.isfinite(a).all():
            raise RuntimeError("non-finite action rejected")
        a = np.clip(a, self.lower, self.upper)
        if self.last is not None:
            a = self.last + np.clip(a - self.last, -self.max_step, self.max_step)
        self.last = a
        return a


class SeeingTouchLeRobotPolicy:
    """Wraps ResNetFMRuntime with LeRobot observation/action dict conventions."""

    def __init__(self, checkpoint, device="cuda", front_key="front", wrist_key="wrist", joint_key="{}.pos", runtime=None):
        if runtime is None:
            from .runtime import ResNetFMRuntime

            runtime = ResNetFMRuntime(checkpoint, device)
        if runtime.config.uses_tactile:
            raise ValueError("only display-based / vision policies are supported (no tactile input at deployment)")
        self.rt, self.front_key, self.wrist_key, self.joint_key = runtime, front_key, wrist_key, joint_key

    @property
    def requires_led_display(self) -> bool:
        """vision_led / vision_led_wam were trained with the physical LED display lit; vision_only(_wam) with it off."""
        return self.rt.seeing_mode == "vision_led"

    def reset(self):
        self.rt.reset()

    def state_of(self, obs: dict) -> np.ndarray:
        return np.array([obs[self.joint_key.format(j)] for j in JOINTS], np.float32)

    def select_action(self, obs: dict) -> dict:
        batch = self.rt.make_batch(np.asarray(obs[self.front_key]), np.asarray(obs[self.wrist_key]), self.state_of(obs))
        a = self.rt.denormalize(self.rt.select_action(batch))[0]
        return {self.joint_key.format(j): float(v) for j, v in zip(JOINTS, a)}


def run_episode(robot, policy: SeeingTouchLeRobotPolicy, safety: SafetyFilter, *, allow_hardware: bool = False,
                fps: float = 30.0, max_duration_s: float = 60.0, stop=lambda: False) -> dict:
    """Closed loop: get_observation -> policy -> safety -> send_action, at `fps`, until `stop()` or `max_duration_s`.

    `robot` must already be connected by the caller; `allow_hardware=True` is required unless the object is marked
    as a mock (`robot.is_mock = True`)."""
    if not allow_hardware and not getattr(robot, "is_mock", False):
        raise PermissionError("refusing to command a real robot without allow_hardware=True")
    if max_duration_s <= 0 or fps <= 0:
        raise ValueError("invalid fps / duration")
    policy.reset()
    obs = robot.get_observation()
    safety.reset(policy.state_of(obs))
    steps, t0, period = 0, time.monotonic(), 1.0 / fps
    while not stop() and time.monotonic() - t0 < max_duration_s:
        tick = time.monotonic()
        act = policy.select_action(obs)
        safe = safety(np.array([act[policy.joint_key.format(j)] for j in JOINTS], np.float32))
        robot.send_action({policy.joint_key.format(j): float(v) for j, v in zip(JOINTS, safe)})
        steps += 1
        time.sleep(max(0.0, period - (time.monotonic() - tick)))
        obs = robot.get_observation()
    return dict(steps=steps, seconds=time.monotonic() - t0)
