from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReliabilityBin:
    bin_lo: float
    bin_hi: float
    count: int
    avg_p: float
    avg_y: float


def reliability_curve(ps: list[float], ys: list[int], n_bins: int = 10) -> list[ReliabilityBin]:
    bins = [(i / n_bins, (i + 1) / n_bins) for i in range(n_bins)]
    out: list[ReliabilityBin] = []
    for lo, hi in bins:
        idx = [i for i, p in enumerate(ps) if (p >= lo and (p < hi or (hi == 1.0 and p <= 1.0)))]
        if not idx:
            out.append(ReliabilityBin(lo, hi, 0, 0.0, 0.0))
            continue
        avg_p = sum(ps[i] for i in idx) / len(idx)
        avg_y = sum(ys[i] for i in idx) / len(idx)
        out.append(ReliabilityBin(lo, hi, len(idx), avg_p, avg_y))
    return out
