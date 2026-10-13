"""Replay previous and current dispatch scores over the recorded grid (no GPU)."""
import csv
import math
from pathlib import Path

GRID = Path(__file__).parent / "data" / "grid_sweep.csv"
SM = 142


def load():
    geometry, times = {}, {}
    with GRID.open() as stream:
        for row in csv.reader(stream):
            if row[0] == "tile":
                geometry[row[1], int(row[2])] = tuple(map(int, row[3:6]))
            elif row[0] == "time" and row[1] != "path":
                key = row[1], *map(int, row[2:5])
                times.setdefault(key, {})[int(row[5])] = float(row[6])
    return geometry, times


def cost(m, n, tm, tn, tk, blockwise, fixed):
    ctas = ((m + tm - 1) // tm) * ((n + tn - 1) // tn)
    per_cta = tm * tn + (tm + tn) * 50.0 + (0.0 if blockwise else fixed)
    promotion = (tk + 28.0) / tk if blockwise else 1.0
    return math.ceil(ctas / SM) * per_cta * promotion


def evaluate(geometry, times, path, k, fixed):
    regrets = []
    hits = 0
    for (p, m, n, depth), measured in sorted(times.items()):
        if p != path or depth != k:
            continue
        candidates = sorted(t for t in measured if n % geometry[p, t][1] == 0)
        picked = min(candidates, key=lambda t: cost(m, n, *geometry[p, t], p == "bw", fixed))
        best = min(measured[t] for t in candidates)
        regrets.append(measured[picked] / best)
        hits += measured[picked] <= best + 1e-9
    return max(regrets), sum(regrets) / len(regrets), hits, len(regrets)


def main():
    geometry, times = load()
    print("Recorded-grid regression replay; both K subsets have been inspected during tuning.")
    print("Constants: byte_price=50, promotion_bias=28, candidate per-tensor fixed=6000 (not adopted).")
    for path in ("pt", "bw"):
        for k in sorted({key[3] for key in times}):
            for label, fixed in (("previous", 0), ("candidate", 6000)):
                worst, mean, hits, total = evaluate(geometry, times, path, k, fixed)
                print(f"{path} K={k} {label}: worst={worst:.3f} mean={mean:.3f} hits={hits}/{total}")


if __name__ == "__main__":
    main()
