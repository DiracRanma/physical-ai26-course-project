"""Experimental expert router. Evidence must come from observations, not simulator truth."""
from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Optional, Sequence


ORDER = ("green_block", "blue_block", "red_block")


class Phase(str, Enum):
    LOCATE = "locate"
    GRASP = "grasp"
    CARRY = "carry"
    VERIFY = "verify"
    COMPLETE = "complete"


@dataclass(frozen=True)
class Evidence:
    # Pose and checks are supplied by the caller's RGB / joint observer.
    object_name: str
    xy_m: Optional[tuple[float, float]] = None
    yaw_rad: Optional[float] = None
    confidence: float = 0.0
    held: Optional[bool] = None
    gripper_closed: Optional[bool] = None
    in_box: Optional[bool] = None


@dataclass(frozen=True)
class Route:
    object_name: Optional[str]
    phase: Phase
    action_allowed: bool
    reset_expert: bool = False
    reason: str = ""


class StageRouter:
    def __init__(self, *, pose_frames=3, hold_frames=3, box_frames=5,
                 loss_frames=6, grasp_limit=630, verify_limit=100, settle_frames=30, min_confidence=.7):
        count_values = (pose_frames, hold_frames, box_frames, loss_frames, grasp_limit, verify_limit)
        if min(count_values) < 1 or not 0 <= settle_frames < verify_limit or not 0 <= min_confidence <= 1:
            raise ValueError("Invalid observer thresholds")
        self.pose_frames, self.hold_frames, self.box_frames, self.loss_frames = count_values[:4]
        self.grasp_limit, self.verify_limit = count_values[4:]
        self.min_confidence, self.settle_frames = min_confidence, settle_frames
        self.reset()

    @property
    def target(self):
        return None if self.index == len(ORDER) else ORDER[self.index]

    def reset(self):
        self.index = 0
        self._enter(Phase.LOCATE)

    def _enter(self, phase):
        self.phase = phase
        self.tick = self.stable = self.loss = 0
        self.closed_seen = self.box_confirmed = False
        self.last_pose = None

    def _result(self, *, reset=False, reason=""):
        active = self.phase in (Phase.GRASP, Phase.CARRY)
        retreat = self.phase == Phase.VERIFY and self.tick < self.settle_frames
        return Route(self.target, self.phase, active or retreat, reset, reason)

    def _retry(self, reason):
        self._enter(Phase.LOCATE)
        return self._result(reset=True, reason=reason)

    def update(self, e: Evidence) -> Route:
        if self.phase == Phase.COMPLETE:
            return self._result(reason="all three verified in order")
        if e.object_name != self.target:
            # Never allow a wrong-object observation to advance the sequence.
            self.stable = self.loss = 0
            return Route(self.target, self.phase, False, reason="wrong-object observation")
        self.tick += 1

        if self.phase == Phase.LOCATE:
            valid = (e.xy_m is not None and len(e.xy_m) == 2 and e.yaw_rad is not None
                     and math.isfinite(e.yaw_rad) and all(math.isfinite(x) for x in e.xy_m)
                     and e.confidence >= self.min_confidence)
            consistent = valid
            if valid and self.last_pose is not None:
                xy, yaw = self.last_pose
                angle = abs((e.yaw_rad-yaw+math.pi/2) % math.pi-math.pi/2)
                consistent = math.dist(e.xy_m,xy) <= .015 and angle <= math.radians(12)
            self.last_pose = (e.xy_m,e.yaw_rad) if valid else None
            self.stable = self.stable+1 if consistent else int(valid)
            if self.stable >= self.pose_frames:
                self._enter(Phase.GRASP)
                return self._result(reset=True, reason="stable target pose")
            return self._result(reason="waiting for target pose")

        if self.phase == Phase.GRASP:
            self.closed_seen |= e.gripper_closed is True
            self.stable = self.stable+1 if self.closed_seen and e.held is True else 0
            if self.stable >= self.hold_frames:
                self._enter(Phase.CARRY)
                return self._result(reason="stable hold")
            if (self.closed_seen and e.gripper_closed is False and e.held is not True
                    or self.tick >= self.grasp_limit):
                return self._retry("grasp not confirmed")
            return self._result()

        if self.phase == Phase.CARRY:
            if e.gripper_closed is False:
                self._enter(Phase.VERIFY)
                return self._result(reason="released, awaiting visual box confirmation")
            self.loss = self.loss+1 if e.held is False else 0
            if self.loss >= self.loss_frames:
                return self._retry("lost current object")
            return self._result()

        if self.phase == Phase.VERIFY:
            self.stable = self.stable+1 if e.in_box is True and e.gripper_closed is False else 0
            if e.in_box is False:
                self.box_confirmed = False
            elif self.stable >= self.box_frames:
                self.box_confirmed = True
            if self.box_confirmed and self.tick >= self.settle_frames:
                self.index += 1
                self._enter(Phase.COMPLETE if self.target is None else Phase.LOCATE)
                return self._result(reset=True, reason="object verified inside box")
            if self.tick >= self.verify_limit:
                return self._retry("box placement not confirmed")
            return self._result(reason="waiting for box confirmation")

        raise RuntimeError(self.phase)


class RoutedExperts:
    """Adapter for three callable policies and an RGB/joint-only evidence provider.

    The caller supplies a hold action for LOCATE/VERIFY, and an expert callback
    returning the ordinary eight-dimensional course action. Thresholds and
    detector behavior must be validated in simulation before a scored claim.
    """
    def __init__(self, router: StageRouter, observer: Callable, expert_action: Callable,
                 reset_expert: Callable, hold_action: Callable):
        self.router = router
        self.observer = observer
        self.expert_action = expert_action
        self.reset_expert = reset_expert
        self.hold_action = hold_action

    def step(self, observation) -> tuple[Sequence[float], Route]:
        target = self.router.target
        if target is None:
            return self.hold_action(observation), self.router._result(reason="all three verified")
        route = self.router.update(self.observer(observation, target))
        if route.reset_expert and route.object_name is not None:
            self.reset_expert(route.object_name)
        if route.action_allowed:
            return self.expert_action(route.object_name, observation), route
        return self.hold_action(observation), route
