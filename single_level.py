"""Single-level multi-objective MILP for the bi-level CLRP with obnoxious
effects (Ma et al. 2021), reformulated as min(F1, F2) over all variables jointly.

This is the model the bi-level Pareto front MUST be a subset of (in dominance).
We trace the Pareto front via epsilon-constraint on F1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import gurobipy as gp
from gurobipy import GRB

from instance import Instance


@dataclass
class Solution:
    F1: float
    F2: float
    x: dict[int, int]
    z: dict[tuple[int, int], int]
    y: dict[tuple[int, int, int], int]
    routes: list[tuple[int, list[int]]]   # (vehicle, [center, gen, gen, ..., center])
    open_centers: list[int]


def _build_base_model(inst: Instance, name: str,
                      time_limit: float | None = None) -> tuple[gp.Model, dict]:
    """Build the shared MILP (variables + constraints), return (model, vars)."""
    m = gp.Model(name)
    m.Params.OutputFlag = 1
    if time_limit is not None:
        m.Params.TimeLimit = time_limit

    P, R, V = inst.P, inst.R, inst.V
    N = inst.N

    # --- Variables ---
    x = m.addVars(R, vtype=GRB.BINARY, name="x")
    z = m.addVars(P, R, vtype=GRB.BINARY, name="z")
    y = m.addVars(N, N, V, vtype=GRB.BINARY, name="y")
    # Vehicle load on arc (i,j) by vehicle k
    C = m.addVars(N, N, V, lb=0.0, name="C")

    # No self-loops; also forbid arcs between recycling centers (vehicles
    # never deadhead between depots).
    for i in N:
        for k in V:
            m.addConstr(y[i, i, k] == 0, name=f"noloop_{i}_{k}")
    for i in R:
        for j in R:
            if i == j:
                continue
            for k in V:
                m.addConstr(y[i, j, k] == 0, name=f"no_RR_{i}_{j}_{k}")

    # (3) at least one center open
    m.addConstr(gp.quicksum(x[l] for l in R) >= 1, name="atleast1")

    # (4) center capacity (waste arriving must respect Q_l)
    # using sum_i q_i z_il <= Q_l x_l (closed form via constraint 14)
    for l in R:
        m.addConstr(
            gp.quicksum(inst.q[i] * z[i, l] for i in P) <= inst.Q[l] * x[l],
            name=f"cap_{l}",
        )

    # (7) each generation node visited by exactly one vehicle (degree-in)
    for j in P:
        m.addConstr(
            gp.quicksum(y[i, j, k] for i in N for k in V if i != j) == 1,
            name=f"visit_{j}",
        )

    # (8) flow balance per vehicle at each generation node (in = out)
    for j in P:
        for k in V:
            m.addConstr(
                gp.quicksum(y[i, j, k] for i in N if i != j)
                == gp.quicksum(y[j, i, k] for i in N if i != j),
                name=f"flow_{j}_{k}",
            )

    # (9) each generation node assigned to exactly one open center
    for i in P:
        m.addConstr(gp.quicksum(z[i, l] for l in R) == 1, name=f"assign_{i}")

    # (10) z_il <= x_l (assign only to open centers)
    for i in P:
        for l in R:
            m.addConstr(z[i, l] <= x[l], name=f"zx_{i}_{l}")

    # Vehicle uses center l only if l open: y_{l,j,k} <= x_l  and  y_{j,l,k} <= x_l
    for l in R:
        for j in N:
            for k in V:
                if j == l:
                    continue
                m.addConstr(y[l, j, k] <= x[l], name=f"yx_out_{l}_{j}_{k}")
                m.addConstr(y[j, l, k] <= x[l], name=f"yx_in_{j}_{l}_{k}")

    # Linking: if vehicle k visits gen i and arrives from center l, then i is
    # assigned to l. We use a weaker route-coupling: each vehicle starts and
    # ends at the same center, and any gen visited by that vehicle is assigned
    # to that center. We enforce via an auxiliary "vehicle uses center" variable.
    u = m.addVars(R, V, vtype=GRB.BINARY, name="u")  # vehicle k starts at center l
    for k in V:
        # vehicle uses at most one center
        m.addConstr(gp.quicksum(u[l, k] for l in R) <= 1, name=f"u_one_{k}")
        for l in R:
            # if vehicle leaves center l (sum of out-arcs from l > 0) then u[l,k]=1
            m.addConstr(
                gp.quicksum(y[l, j, k] for j in P) <= len(P) * u[l, k],
                name=f"u_link_out_{l}_{k}",
            )
            # symmetric for arrivals
            m.addConstr(
                gp.quicksum(y[j, l, k] for j in P) <= len(P) * u[l, k],
                name=f"u_link_in_{l}_{k}",
            )
            # vehicle k starts and returns the same number of times at center l:
            m.addConstr(
                gp.quicksum(y[l, j, k] for j in P)
                == gp.quicksum(y[j, l, k] for j in P),
                name=f"u_balance_{l}_{k}",
            )
            # cap: vehicle starts at l at most once
            m.addConstr(
                gp.quicksum(y[l, j, k] for j in P) <= u[l, k],
                name=f"u_cap_{l}_{k}",
            )
        # if u[l,k]=1 then vehicle MUST be used at l: this is implied by the
        # link above; no extra constraint needed.

    # If gen j is visited by vehicle k that uses center l, then z[j,l] = 1.
    # We enforce: visit_{j,k,l} = 1 implies z[j,l] = 1, where visit is the AND
    # of "k visits j" and "u[l,k]=1". A linear surrogate:
    #   z[j,l] >= (sum_i y[i,j,k]) + u[l,k] - 1
    for j in P:
        for l in R:
            for k in V:
                visited_by_k = gp.quicksum(y[i, j, k] for i in N if i != j)
                m.addConstr(
                    z[j, l] >= visited_by_k + u[l, k] - 1,
                    name=f"zlink_{j}_{l}_{k}",
                )

    # (13) load on arcs between two recycling centers is 0
    for i in R:
        for j in R:
            for k in V:
                if i != j:
                    m.addConstr(C[i, j, k] == 0, name=f"C_RR_{i}_{j}_{k}")

    # (15) C[i,j,k] <= C_cap[k] * y[i,j,k]
    for i in N:
        for j in N:
            for k in V:
                if i == j:
                    continue
                m.addConstr(
                    C[i, j, k] <= inst.C_cap[k] * y[i, j, k],
                    name=f"Ccap_{i}_{j}_{k}",
                )

    # (16) flow conservation of LOAD at generation nodes:
    # outgoing load - incoming load = q_i  (vehicle picks up q_i at i)
    for i in P:
        for k in V:
            m.addConstr(
                gp.quicksum(C[i, j, k] for j in N if j != i)
                - gp.quicksum(C[j, i, k] for j in N if j != i)
                == inst.q[i] * gp.quicksum(y[j, i, k] for j in N if j != i),
                name=f"loadflow_{i}_{k}",
            )

    # (17) max vehicles per center
    for l in R:
        m.addConstr(
            gp.quicksum(u[l, k] for k in V) <= inst.K[l] * x[l],
            name=f"Kmax_{l}",
        )

    # Vehicles depart from a center empty (load on arc center -> first gen
    # equals q of that gen). Implicit through (16) starting at C=0 at center.
    # We need C[l, j, k] <= q_j to be tight; (16) at j enforces it.
    # We also want incoming load to a center equal to total picked up:
    # sum_i C[i, l, k] = sum_{j visited by k started at l} q_j.
    # This is implied by (16) summed over P; no extra constraint.

    return m, {"x": x, "z": z, "y": y, "C": C, "u": u}


def _F1_expr(inst: Instance, V: dict) -> gp.LinExpr:
    """F1 = sum_{i in P, l in R} (L_l/Q_l) * omega_il * p_i * z_il."""
    z = V["z"]
    expr = gp.LinExpr()
    for i in inst.P:
        for l in inst.R:
            coef = (inst.L[l] / inst.Q[l]) * inst.omega(l, i) * inst.p[i]
            if coef != 0:
                expr.add(z[i, l], coef)
    return expr


def _F2_expr(inst: Instance, V: dict) -> gp.LinExpr:
    """F2 = sum_l F^R_l x_l + sum_l A_l (sum_i q_i z_il)
              + sum h_ij y_ijk + sum_{l,j,k} F^V_k y_ijk * 1{j in P}."""
    x, z, y = V["x"], V["z"], V["y"]
    expr = gp.LinExpr()
    # opening costs
    for l in inst.R:
        expr.add(x[l], inst.F_R[l])
    # handling costs (closed form A_l * sum_i q_i z_il)
    for l in inst.R:
        for i in inst.P:
            expr.add(z[i, l], inst.A[l] * inst.q[i])
    # traveling costs
    for i in inst.N:
        for j in inst.N:
            if i == j:
                continue
            d_ij = inst.euclid(i, j) * inst.h_unit
            for k in inst.V:
                if d_ij != 0:
                    expr.add(y[i, j, k], d_ij)
    # vehicle fixed costs (charge once per vehicle that leaves a center)
    for l in inst.R:
        for j in inst.P:
            for k in inst.V:
                expr.add(y[l, j, k], inst.F_V[k])
    return expr


def _extract_solution(inst: Instance, V: dict, m: gp.Model) -> Solution:
    x = {l: int(round(V["x"][l].X)) for l in inst.R}
    z = {(i, l): int(round(V["z"][i, l].X)) for i in inst.P for l in inst.R}
    y = {(i, j, k): int(round(V["y"][i, j, k].X))
         for i in inst.N for j in inst.N for k in inst.V if i != j}
    F1_val = _F1_expr(inst, V).getValue()
    F2_val = _F2_expr(inst, V).getValue()
    routes = _trace_routes(inst, y)
    return Solution(F1=F1_val, F2=F2_val, x=x, z=z, y=y,
                    routes=routes,
                    open_centers=[l for l in inst.R if x[l] == 1])


def _trace_routes(inst: Instance, y: dict) -> list[tuple[int, list[int]]]:
    routes = []
    for k in inst.V:
        # find center this vehicle starts at
        start = None
        for l in inst.R:
            if any(y.get((l, j, k), 0) == 1 for j in inst.P):
                start = l
                break
        if start is None:
            continue
        path = [start]
        cur = start
        visited = {start}
        while True:
            nxt = None
            for j in inst.N:
                if j != cur and y.get((cur, j, k), 0) == 1 and j not in visited:
                    nxt = j
                    break
            if nxt is None:
                # close the loop if we can return to start
                if y.get((cur, start, k), 0) == 1:
                    path.append(start)
                break
            path.append(nxt)
            visited.add(nxt)
            cur = nxt
            if cur in inst.R:
                break
        routes.append((k, path))
    return routes


def solve_F1(inst: Instance) -> Solution:
    m, V = _build_base_model(inst, "min_F1")
    m.setObjective(_F1_expr(inst, V), GRB.MINIMIZE)
    m.optimize()
    return _extract_solution(inst, V, m)


def solve_F2(inst: Instance) -> Solution:
    m, V = _build_base_model(inst, "min_F2")
    m.setObjective(_F2_expr(inst, V), GRB.MINIMIZE)
    m.optimize()
    return _extract_solution(inst, V, m)


def solve_eps_F2_le(inst: Instance, eps: float) -> Solution | None:
    """Minimize F1 subject to F2 <= eps."""
    m, V = _build_base_model(inst, f"eps_F2le_{eps}")
    m.addConstr(_F2_expr(inst, V) <= eps, name="eps_F2")
    m.setObjective(_F1_expr(inst, V), GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return None
    return _extract_solution(inst, V, m)


def solve_eps_F1_le(inst: Instance, eps: float) -> Solution | None:
    """Minimize F2 subject to F1 <= eps."""
    m, V = _build_base_model(inst, f"eps_F1le_{eps}")
    m.addConstr(_F1_expr(inst, V) <= eps + 1e-6, name="eps_F1")
    m.setObjective(_F2_expr(inst, V), GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return None
    return _extract_solution(inst, V, m)


def pareto_front(inst: Instance, n_steps: int = 12) -> list[Solution]:
    """Trace the Pareto front via epsilon-constraint on F1.

    Sweeps F1 from its minimum (lex-min F1) to its value at the F2 optimum,
    minimizing F2 at each F1 cap.
    """
    sol_F1 = solve_F1(inst)
    sol_F2 = solve_F2(inst)
    F1_min = sol_F1.F1
    F1_max = sol_F2.F1   # F1 evaluated at the F2-optimum
    if F1_max < F1_min:
        F1_min, F1_max = F1_max, F1_min

    front = []
    seen: set[tuple[float, float]] = set()

    def _add(sol: Solution):
        key = (round(sol.F1, 4), round(sol.F2, 4))
        if key not in seen:
            seen.add(key)
            front.append(sol)

    _add(sol_F1)
    _add(sol_F2)

    if F1_max - F1_min < 1e-9:
        return front

    eps_values = [F1_min + (F1_max - F1_min) * i / (n_steps - 1)
                  for i in range(n_steps)]
    for eps in eps_values:
        sol = solve_eps_F1_le(inst, eps)
        if sol is not None:
            _add(sol)

    front.sort(key=lambda s: s.F1)
    return front


if __name__ == "__main__":
    from instance import toy_instance
    inst = toy_instance()

    print("=== min F1 (obnoxious only) ===")
    s1 = solve_F1(inst)
    print(f"F1={s1.F1:.2f} F2={s1.F2:.2f} open={s1.open_centers}")
    for k, path in s1.routes:
        print(f"  vehicle {k}: {path}")

    print("\n=== min F2 (cost only) ===")
    s2 = solve_F2(inst)
    print(f"F1={s2.F1:.2f} F2={s2.F2:.2f} open={s2.open_centers}")
    for k, path in s2.routes:
        print(f"  vehicle {k}: {path}")

    print("\n=== Pareto front (single-level) ===")
    front = pareto_front(inst, n_steps=10)
    print(f"{'F1':>10}  {'F2':>10}  open")
    for s in front:
        print(f"{s.F1:>10.2f}  {s.F2:>10.2f}  {s.open_centers}")
