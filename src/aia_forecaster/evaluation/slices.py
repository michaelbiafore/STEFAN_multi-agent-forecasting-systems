from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HorizonBucket:
    name: str
    lo_hours: float
    hi_hours: float


DEFAULT_HORIZON_BUCKETS: list[HorizonBucket] = [
    HorizonBucket("lt_24h", 0.0, 24.0),
    HorizonBucket("1_3d", 24.0, 72.0),
    HorizonBucket("3_7d", 72.0, 168.0),
    HorizonBucket("1_4w", 168.0, 672.0),
    HorizonBucket("gt_4w", 672.0, 1e9),
]
