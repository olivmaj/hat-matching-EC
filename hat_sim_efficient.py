"""
hat_sim.py — Hat Matching Party Simulation
==========================================
Exact simulation of your original algorithm, compiled to native machine
code via Numba JIT and parallelized across trials.

Algorithm:
  Each trial: n guests processed in random order. Each guest has a hat value
  drawn from Uniform[0,1] and a steal probability from Uniform[0, p_max].
  A "stealing" guest picks uniformly from available hats with higher value
  than their own (falls back to random if none exist). We count how many
  guests end up with their own hat.

Performance (8-core machine, approximate):
  n=1,000   trials=2,000  ~  2s
  n=5,000   trials=500    ~ 10s
  n=10,000  trials=200    ~ 20s
  n=50,000  trials=50     ~ 80s

Usage:
  python hat_sim.py                                  # defaults
  python hat_sim.py --n 10000 --trials 500
  python hat_sim.py --n 50000 --trials 50 --pmax 0.5
  python hat_sim.py --n 50000 --trials 50 --pmax 0.0   # no stealing (classic)

Requires: numpy, numba  (pip install numpy numba)
"""

import numpy as np
import numba as nb
import time
import argparse
from math import exp, log
from collections import Counter
import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# Core simulation — JIT compiled
# ---------------------------------------------------------------------------

@nb.njit(cache=True)
def _simulate_trial(n, hat_values, steal_probs, rand_steal, rand_choice):
    """
    Single trial. O(n^2) worst case but compiled to C speed by Numba.
    Pool maintained as a swap-to-end array for O(1) removal.
    """
    pool = np.arange(n)
    correct = 0

    for i in range(n):
        my_val     = hat_values[i]
        will_steal = rand_steal[i] < steal_probs[i]
        pool_size  = n - i

        if will_steal:
            # Count and collect better hats
            n_better = 0
            for j in range(pool_size):
                if hat_values[pool[j]] > my_val:
                    n_better += 1

            if n_better > 0:
                # Pick the k-th better hat (k uniform in [0, n_better))
                k = int(rand_choice[i] * n_better)
                count = 0
                chosen = pool[0]
                for j in range(pool_size):
                    if hat_values[pool[j]] > my_val:
                        if count == k:
                            chosen = pool[j]
                            swap_j = j
                            break
                        count += 1
            else:
                # No better hats — pick randomly
                k = int(rand_choice[i] * pool_size)
                chosen = pool[k]
                swap_j = k
        else:
            k = int(rand_choice[i] * pool_size)
            chosen = pool[k]
            swap_j = k

        if chosen == i:
            correct += 1

        # Remove chosen: swap with last element
        pool[swap_j] = pool[pool_size - 1]

    return correct


@nb.njit(cache=True, parallel=True)
def _simulate_all(n, trials, hat_values_all, steal_probs_all,
                  rand_steal_all, rand_choice_all):
    results = np.zeros(trials, dtype=np.int32)
    for t in nb.prange(trials):
        results[t] = _simulate_trial(
            n,
            hat_values_all[t],
            steal_probs_all[t],
            rand_steal_all[t],
            rand_choice_all[t],
        )
    return results


def simulate(n: int, trials: int, p_max: float,
             rng: np.random.Generator) -> np.ndarray:
    hv = rng.uniform(0, 1,     (trials, n)).astype(np.float64)
    sp = rng.uniform(0, p_max, (trials, n)).astype(np.float64)
    rs = rng.uniform(0, 1,     (trials, n)).astype(np.float64)
    rc = rng.uniform(0, 1,     (trials, n)).astype(np.float64)
    return _simulate_all(n, trials, hv, sp, rs, rc)


# ---------------------------------------------------------------------------
# Statistics & reporting
# ---------------------------------------------------------------------------

def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    lp = -lam + k * log(lam) - sum(log(i) for i in range(1, k + 1))
    return exp(lp)


def run(n: int, trials: int, p_max: float, seed: int = 42):
    rng = np.random.default_rng(seed)

    print("  Compiling JIT kernel... ", end="", flush=True)
    _warm = np.random.default_rng(0)
    simulate(min(n, 10), 2, p_max, _warm)
    print("done.")

    t0      = time.perf_counter()
    results = simulate(n, trials, p_max, rng)
    elapsed = time.perf_counter() - t0

    mean  = float(np.mean(results))
    var   = float(np.var(results))
    ratio = var / mean if mean > 0 else float('nan')
    return results, mean, var, ratio, elapsed


def report(n, trials, p_max, seed, results, mean, var, ratio, elapsed):
    w = 58
    print(f"\n{'='*w}")
    print(f"  Hat Matching Simulation")
    print(f"{'='*w}")
    print(f"  Guests (n)       : {n:>12,}")
    print(f"  Trials           : {trials:>12,}")
    print(f"  Max steal prob   : {p_max:>12.2f}")
    print(f"  Seed             : {seed:>12}")
    print(f"  Wall time        : {elapsed:>11.2f}s")
    print(f"{'='*w}")
    print(f"  Mean             : {mean:>12.4f}")
    print(f"  Variance         : {var:>12.4f}")

    if abs(ratio - 1) < 0.10:
        verdict = "strong Poisson signal"
    elif abs(ratio - 1) < 0.20:
        verdict = "consistent with Poisson"
    else:
        verdict = "deviates from Poisson"
    print(f"  Var / Mean       : {ratio:>12.4f}  ({verdict})")
    print(f"{'='*w}")

    c     = Counter(results.tolist())
    max_k = max(c)
    print(f"\n  k    sim_freq   Poisson({mean:.3f})   bar (sim)")
    print(f"  " + "-"*64)
    for k in range(max_k + 1):
        freq = c.get(k, 0) / trials
        pois = poisson_pmf(k, mean)
        bar  = '█' * int(freq * 60)
        diff = freq - pois
        sign = '+' if diff >= 0 else '-'
        print(f"  {k:<4} {freq:>8.4f}   {pois:>8.4f}  ({sign}{abs(diff):.4f})  {bar}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n",      type=int,   default=1000,
                        help="Number of guests           (default: 1000)")
    parser.add_argument("--trials", type=int,   default=500,
                        help="Number of Monte Carlo trials (default: 500)")
    parser.add_argument("--pmax",   type=float, default=1.0,
                        help="Max stealing probability    (default: 1.0)")
    parser.add_argument("--seed",   type=int,   default=42,
                        help="Random seed                 (default: 42)")
    args = parser.parse_args()

    print(f"\n  n={args.n:,}  trials={args.trials:,}  pmax={args.pmax:.2f}  seed={args.seed}")
    results, mean, var, ratio, elapsed = run(
        args.n, args.trials, args.pmax, args.seed
    )
    report(args.n, args.trials, args.pmax, args.seed,
           results, mean, var, ratio, elapsed)
