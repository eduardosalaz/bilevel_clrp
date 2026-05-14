"""Compare single-level vs bi-level Pareto fronts on the toy instance.

Reports:
- Both fronts as tables
- Number of single-level Pareto points NOT achievable by bi-level
- Worst-case F2 cost of the obnoxious-reduction the bi-level discards
- Plot saved to fronts.png
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # no display
import matplotlib.pyplot as plt

from instance import toy_instance
from single_level import pareto_front
from bilevel import bilevel_pareto_front


def _dominates(a, b, tol=1e-6) -> bool:
    """a dominates b iff a is weakly better in both and strictly better in one."""
    return (a.F1 <= b.F1 + tol and a.F2 <= b.F2 + tol and
            (a.F1 < b.F1 - tol or a.F2 < b.F2 - tol))


def main():
    inst = toy_instance()

    print(f"Instance: {inst.name}  (|P|={len(inst.P)} |R|={len(inst.R)} |V|={len(inst.V)})")
    print(f"Total demand: {sum(inst.q.values())}, capacity per center: {list(inst.Q.values())}")
    print()

    sl = pareto_front(inst, n_steps=12)
    bl = bilevel_pareto_front(inst, n_steps=12)

    print("=== Single-level Pareto front ===")
    print(f"{'F1':>10}  {'F2':>10}  open")
    for s in sl:
        print(f"{s.F1:>10.2f}  {s.F2:>10.2f}  {s.open_centers}")

    print("\n=== Bi-level (optimistic) Pareto front ===")
    print(f"{'F1':>10}  {'F2':>10}  open")
    for s in bl:
        print(f"{s.F1:>10.2f}  {s.F2:>10.2f}  {s.open_centers}")

    # Identify single-level points not dominated by any bi-level point
    discarded = []
    for s in sl:
        if not any(_dominates(b, s) or
                   (abs(b.F1 - s.F1) < 1e-6 and abs(b.F2 - s.F2) < 1e-6)
                   for b in bl):
            discarded.append(s)

    print(f"\n=== Pareto points lost by bi-level: {len(discarded)} ===")
    for s in discarded:
        # find the cheapest bi-level point with F1 <= s.F1 to compare
        comparables = [b for b in bl if b.F1 <= s.F1 + 1e-6]
        if comparables:
            best = min(comparables, key=lambda b: b.F2)
            print(f"  lost: F1={s.F1:.2f}, F2={s.F2:.2f}, open={s.open_centers}")
            print(f"        bi-level alternative at same/lower F1 has F2={best.F2:.2f} "
                  f"(extra obnoxious effect = {best.F1 - s.F1:.2f} for {s.F2 - best.F2:.2f} F2 savings)")
        else:
            print(f"  lost: F1={s.F1:.2f}, F2={s.F2:.2f}, open={s.open_centers}  "
                  f"(no bi-level point at F1 <= {s.F1:.2f})")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5))
    sl_F1 = [s.F1 for s in sl]
    sl_F2 = [s.F2 for s in sl]
    bl_F1 = [s.F1 for s in bl]
    bl_F2 = [s.F2 for s in bl]
    ax.plot(sl_F1, sl_F2, "o-", color="tab:blue", label="Single-level", markersize=8)
    ax.plot(bl_F1, bl_F2, "s--", color="tab:red", label="Bi-level (optimistic)", markersize=8)
    for s in discarded:
        ax.annotate(
            f"lost\nopen={s.open_centers}",
            xy=(s.F1, s.F2),
            xytext=(s.F1 + 200, s.F2 + 8),
            fontsize=8,
            color="tab:blue",
        )
    ax.set_xlabel("F1 (obnoxious effects)")
    ax.set_ylabel("F2 (economic cost)")
    ax.set_title(f"Pareto fronts on {inst.name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("fronts.png", dpi=140)
    print("\nPlot saved to fronts.png")


if __name__ == "__main__":
    main()
