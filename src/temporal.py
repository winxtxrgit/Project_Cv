"""Logic across time: smooth each slot's state over the last few frames of one camera.

A single frame can miss a car (a passer-by, a shadow, a low-confidence box). A parked car
stays for many frames, so a slot should only change state when the evidence persists.
"""
from collections import deque

import numpy as np


class SlotSmoother:
    """Causal per-slot smoothing (uses only the current and past frames, so it runs live).

    window: number of most recent frames kept.
    mode "vote": occupied when at least `need` of the kept frames say occupied.
    mode "hysteresis": the state flips only after `need` consecutive frames disagree with it.
    """

    def __init__(self, window=3, need=2, mode="vote"):
        if not 1 <= need <= window:
            raise ValueError("need must be between 1 and window")
        self.window, self.need, self.mode = window, need, mode
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.window)
        self.state = None
        self.streak = None

    def update(self, frame_states):
        current = np.asarray(frame_states, dtype=int)
        if self.state is not None and len(current) != len(self.state):
            self.reset()  # a different set of slots means a different camera
        self.history.append(current)
        if self.mode == "vote":
            self.state = (np.sum(self.history, axis=0) >= min(self.need, len(self.history))).astype(int)
            return self.state.copy()
        if self.state is None:
            self.state, self.streak = current.copy(), np.zeros_like(current)
            return self.state.copy()
        disagree = current != self.state
        self.streak = np.where(disagree, self.streak + 1, 0)
        flip = self.streak >= self.need
        self.state = np.where(flip, current, self.state)
        self.streak[flip] = 0
        return self.state.copy()


def smooth_sequence(frames, window, need, mode="vote"):
    """Run a fresh smoother over a list of per-frame slot states and return the last output."""
    smoother = SlotSmoother(window, need, mode)
    output = None
    for states in frames:
        output = smoother.update(states)
    return output
