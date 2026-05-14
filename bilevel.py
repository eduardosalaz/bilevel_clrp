"""Bi-level CLRP solved by leader enumeration + optimistic follower MILP.

For each feasible leader decision x in {0,1}^|R|:
  1. Fix x, solve the follower problem  min f(y, z)  to get f*(x).
  2. Constrain f = f*(x), then sweep epsilon-constraint on F1 to trace the
     "optimistic" bi-level Pareto sub-front for this x.
  3. Pool sub-fronts across all x and take non-dominated points.

Optimistic bi-level: when the follower has multiple cost-equivalent optima,
the leader is allowed to pick whichever minimizes its own objectives. This is
the *most generous* interpretation of the bi-level — if even this cannot match
the single-level front, the bi-level is strictly losing Pareto points.
"""

from __future__ import annotations

from itertools import product
import gurobipy as gp
from gurobipy import GRB

from instance import Instance
from single_level import (
    Solution,
    _build_base_model,
    _F1_expr,
    _F2_expr,
    _extract_solution,
)


def _follower_obj(inst: Instance, V: dict) -> gp.LinExpr:
    """f = sum h_ij y_ijk + sum_{l in R, j in P} F^V_k y_ljk."""
    y = V["y"]
    expr = gp.LinExpr()
    for i in inst.N:
        for j in inst.N:
            if i == j:
                continue
            d_ij = inst.euclid(i, j) * inst.h_unit
            for k in inst.V:
                if d_ij != 0:
                    expr.add(y[i, j, k], d_ij)
    for l in inst.R:
        for j in inst.P:
            for k in inst.V:
                expr.add(y[l, j, k], inst.F_V[k])
    return expr


def _fix_x(model: gp.Model, V: dict, inst: Instance, x_fixed: dict[int, int]) -> None:
    for l in inst.R:
        model.addConstr(V["x"][l] == x_fixed[l], name=f"fixx_{l}")


def feasible_leader_decisions(inst: Instance) -> list[dict[int, int]]:
    """Enumerate x in {0,1}^|R| that satisfy the capacity feasibility check
    sum_{l open} Q_l >= total demand and at least one center open."""
    total_demand = sum(inst.q.values())
    out = []
    for bits in product([0, 1], repeat=len(inst.R)):
        x = {l: b for l, b in zip(inst.R, bits)}
        if sum(x.values()) == 0:
            continue
        cap_open = sum(inst.Q[l] for l in inst.R if x[l] == 1)
        if cap_open + 1e-9 < total_demand:
            continue
        out.append(x)
    return out


def follower_optimum(inst: Instance, x_fixed: dict[int, int]) -> float | None:
    """Return f* given fixed x (or None if infeasible)."""
    m, V = _build_base_model(inst, "follower")
    _fix_x(m, V, inst, x_fixed)
    m.setObjective(_follower_obj(inst, V), GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return None
    return m.ObjVal


def optimistic_subfront(inst: Instance, x_fixed: dict[int, int],
                        n_steps: int = 8, tol: float = 1e-4) -> list[Solution]:
    """Trace the bi-level Pareto sub-front for a fixed leader decision x,
    restricted to follower-optimal solutions (f = f*)."""
    f_star = follower_optimum(inst, x_fixed)
    if f_star is None:
        return []

    def _solve(objective, constraints):
        m, V = _build_base_model(inst, "subfront")
        _fix_x(m, V, inst, x_fixed)
        m.addConstr(_follower_obj(inst, V) <= f_star + tol, name="f_star_ub")
        m.addConstr(_follower_obj(inst, V) >= f_star - tol, name="f_star_lb")
        for c in constraints:
            c(m, V)
        m.setObjective(objective(inst, V), GRB.MINIMIZE)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            return None
        return _extract_solution(inst, V, m)

    sol_F1 = _solve(_F1_expr, [])
    sol_F2 = _solve(_F2_expr, [])
    if sol_F1 is None or sol_F2 is None:
        return []

    F1_lo, F1_hi = sol_F1.F1, sol_F2.F1
    if F1_hi < F1_lo:
        F1_lo, F1_hi = F1_hi, F1_lo

    points = [sol_F1, sol_F2]
    if F1_hi - F1_lo > 1e-6:
        eps_values = [F1_lo + (F1_hi - F1_lo) * i / (n_steps - 1)
                      for i in range(n_steps)]
        for eps in eps_values:
            sol = _solve(_F2_expr,
                         [lambda m, V, e=eps: m.addConstr(_F1_expr(inst, V) <= e + 1e-6)])
            if sol is not None:
                points.append(sol)

    return points


def pessimistic_subfront(inst: Instance, x_fixed: dict[int, int],
                         n_steps: int = 8, tol: float = 1e-4) -> list[Solution]:
    """Pessimistic bi-level sub-front for fixed x.

    For each F1 level achievable at f = f*, find the WORST (max) F2. The result
    is the upper-right "anti-Pareto" boundary of the follower-optimal feasible
    region. The leader is guaranteed (at worst) to land somewhere on this curve.
    """
    f_star = follower_optimum(inst, x_fixed)
    if f_star is None:
        return []

    def _solve(obj_fn, sense, extra_constraints):
        m, V = _build_base_model(inst, "psubfront")
        _fix_x(m, V, inst, x_fixed)
        m.addConstr(_follower_obj(inst, V) <= f_star + tol, name="f_star_ub")
        m.addConstr(_follower_obj(inst, V) >= f_star - tol, name="f_star_lb")
        for c in extra_constraints:
            c(m, V)
        m.setObjective(obj_fn(inst, V), sense)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            return None
        return _extract_solution(inst, V, m)

    sol_F1_min = _solve(_F1_expr, GRB.MINIMIZE, [])
    sol_F1_max = _solve(_F1_expr, GRB.MAXIMIZE, [])
    if sol_F1_min is None or sol_F1_max is None:
        return []
    F1_lo, F1_hi = sol_F1_min.F1, sol_F1_max.F1

    points: list[Solution] = []
    if F1_hi - F1_lo < 1e-6:
        sol = _solve(_F2_expr, GRB.MAXIMIZE, [])
        if sol is not None:
            points.append(sol)
        return points

    eps_values = [F1_lo + (F1_hi - F1_lo) * i / (n_steps - 1)
                  for i in range(n_steps)]
    for eps in eps_values:
        sol = _solve(
            _F2_expr, GRB.MAXIMIZE,
            [lambda m, V, e=eps: m.addConstr(_F1_expr(inst, V) <= e + 1e-6,
                                             name="F1_cap")],
        )
        if sol is not None:
            points.append(sol)
    return points


def bilevel_pareto_front_pessimistic(inst: Instance, n_steps: int = 8) -> list[Solution]:
    """Non-dominated set of pessimistic sub-front points across all leader x."""
    pool: list[Solution] = []
    for x in feasible_leader_decisions(inst):
        pool.extend(pessimistic_subfront(inst, x, n_steps=n_steps))
    return _nondominated(pool)


def _nondominated(points: list[Solution]) -> list[Solution]:
    """Filter to non-dominated points in (F1, F2) space (both minimized)."""
    # Sort by F1 then F2; sweep keeping running min F2.
    sorted_pts = sorted(points, key=lambda s: (s.F1, s.F2))
    out = []
    best_F2 = float("inf")
    for s in sorted_pts:
        if s.F2 < best_F2 - 1e-6:
            out.append(s)
            best_F2 = s.F2
    return out


def bilevel_pareto_front(inst: Instance, n_steps: int = 8) -> list[Solution]:
    pool: list[Solution] = []
    for x in feasible_leader_decisions(inst):
        sub = optimistic_subfront(inst, x, n_steps=n_steps)
        pool.extend(sub)
    return _nondominated(pool)


if __name__ == "__main__":
    from instance import toy_instance
    inst = toy_instance()

    print("=== Feasible leader decisions ===")
    for x in feasible_leader_decisions(inst):
        opened = [l for l in inst.R if x[l] == 1]
        f_star = follower_optimum(inst, x)
        print(f"  open={opened}  f*={f_star}")

    print("\n=== Bi-level Pareto front (optimistic) ===")
    front_o = bilevel_pareto_front(inst, n_steps=8)
    print(f"{'F1':>10}  {'F2':>10}  open")
    for s in front_o:
        print(f"{s.F1:>10.2f}  {s.F2:>10.2f}  {s.open_centers}")

    print("\n=== Bi-level Pareto front (pessimistic) ===")
    front_p = bilevel_pareto_front_pessimistic(inst, n_steps=8)
    print(f"{'F1':>10}  {'F2':>10}  open")
    for s in front_p:
        print(f"{s.F1:>10.2f}  {s.F2:>10.2f}  {s.open_centers}")
