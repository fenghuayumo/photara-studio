"""Accumulate multi-view evidence for splitting on one of a Gaussian's local axes.

The caller samples the same fixed, signed anchor on a local axis in each view,
filters visibility, and supplies a directional residual and a unit viewing ray.
A vote requires two different views. Space is bounded in the number of parents.
"""

import numpy as np


class ResidualAxisVotes:
    def __init__(self, parent_count, minimum_angle_degrees=12.0):
        # Two anchors per axis distinguish the opposite sides of a footprint.
        shape = (parent_count, 3, 2)
        self.peak = np.zeros(shape, dtype=np.float32)
        self.peak_ray = np.zeros((*shape, 3), dtype=np.float32)
        self.corroborated = np.zeros(shape, dtype=np.float32)
        self.max_ray_dot = np.cos(np.deg2rad(minimum_angle_degrees))

    def observe(self, parents, axis, side, residual, unit_rays):
        """Observe each visible parent once for this view, axis and anchor."""
        key = (parents, axis, side)
        previous = self.peak[key]
        ray_dot = np.sum(self.peak_ray[key] * unit_rays, axis=1)
        pair = np.where(ray_dot < self.max_ray_dot, np.minimum(previous, residual), 0)
        self.corroborated[key] = np.maximum(self.corroborated[key], pair)

        stronger = residual > previous
        updated = (parents[stronger], axis, side)
        self.peak[updated] = residual[stronger]
        self.peak_ray[updated] = unit_rays[stronger]

    def axis_scores(self):
        """Return the strongest two-view match at either anchor of each axis."""
        return self.corroborated.max(axis=2)
