"""Loader for Prodhon CLRP instances + obnoxious-effect augmentation.

The Prodhon format provides locations, demands, capacities, and opening
costs but no obnoxious-effect parameters. We synthesize them in a
defensible, deterministic way so the comparison is reproducible.
"""

from __future__ import annotations

from pathlib import Path
import math

from instance import Instance


def parse_prodhon(path: str | Path) -> dict:
    """Parse a Prodhon CLRP .dat file. Returns a dict with raw fields."""
    text = Path(path).read_text()
    # Strip blank lines, keep tokens
    tokens = [tok for line in text.splitlines() if line.strip()
              for tok in line.split()]
    it = iter(tokens)

    n_cust = int(next(it))
    n_dep = int(next(it))

    dep_coords = [(float(next(it)), float(next(it))) for _ in range(n_dep)]
    cust_coords = [(float(next(it)), float(next(it))) for _ in range(n_cust)]

    veh_cap = float(next(it))

    dep_cap = [float(next(it)) for _ in range(n_dep)]
    demands = [float(next(it)) for _ in range(n_cust)]
    open_costs = [float(next(it)) for _ in range(n_dep)]

    veh_fixed_cost = float(next(it))
    cost_type = int(next(it))   # 0 = pure routing cost, 1 = scaled

    return dict(
        n_cust=n_cust, n_dep=n_dep,
        dep_coords=dep_coords, cust_coords=cust_coords,
        veh_cap=veh_cap, dep_cap=dep_cap,
        demands=demands, open_costs=open_costs,
        veh_fixed_cost=veh_fixed_cost, cost_type=cost_type,
    )


def to_instance(
    raw: dict,
    name: str,
    n_vehicles: int = 6,
    K_per_depot: int = 2,
    wind_angle_deg: float = 0.0,
    M_base: float = 100.0,
    m_decay: float = 2.5,
    d1: float = 2.0,
    d2: float = 35.0,
    pop_per_demand_unit: float = 50.0,
    A_base: float = 1.0,
    A_spread: float = 0.2,         # A_l = A_base + A_spread * depot_index
    L_frac: float = 0.5,           # L_l = L_frac * Q_l
    h_unit: float = 1.0,
) -> Instance:
    """Convert Prodhon raw dict to our Instance, synthesizing obnoxious-effect
    parameters."""
    n_cust = raw["n_cust"]
    n_dep = raw["n_dep"]

    P = list(range(n_cust))                     # 0..n_cust-1
    R = list(range(1000, 1000 + n_dep))         # offset to avoid collision
    V = list(range(n_vehicles))

    coord = {}
    for i, c in enumerate(raw["cust_coords"]):
        coord[i] = c
    for j, c in enumerate(raw["dep_coords"]):
        coord[1000 + j] = c

    q = {i: raw["demands"][i] for i in P}
    p = {i: pop_per_demand_unit * raw["demands"][i] for i in P}

    Q = {1000 + j: raw["dep_cap"][j] for j in range(n_dep)}
    L = {l: L_frac * Q[l] for l in R}
    F_R = {1000 + j: raw["open_costs"][j] for j in range(n_dep)}
    A = {1000 + j: A_base + A_spread * j for j in range(n_dep)}
    K = {l: K_per_depot for l in R}

    M = {l: M_base for l in R}
    m = {l: m_decay for l in R}
    d1d = {l: d1 for l in R}
    d2d = {l: d2 for l in R}

    C_cap = {k: raw["veh_cap"] for k in V}
    F_V = {k: raw["veh_fixed_cost"] for k in V}

    return Instance(
        name=name,
        P=P, R=R, V=V, coord=coord,
        q=q, p=p, Q=Q, L=L, F_R=F_R, A=A, K=K,
        M=M, m=m, d1=d1d, d2=d2d,
        C_cap=C_cap, F_V=F_V, h_unit=h_unit,
        wind_angle_rad=math.radians(wind_angle_deg),
    )


def prins_20_5_1() -> Instance:
    raw = parse_prodhon(Path(__file__).parent / "data" / "coord20-5-1.dat")
    return to_instance(raw, name="prins-20-5-1")


if __name__ == "__main__":
    inst = prins_20_5_1()
    print(f"Instance: {inst.name}")
    print(f"  |P|={len(inst.P)} |R|={len(inst.R)} |V|={len(inst.V)}")
    print(f"  total demand = {sum(inst.q.values()):.0f}")
    print(f"  depot caps   = {sorted(inst.Q.values())}")
    print(f"  vehicle cap  = {list(inst.C_cap.values())[0]}")
    print(f"  open costs   = {sorted(inst.F_R.values())}")
    print(f"  veh fixed    = {list(inst.F_V.values())[0]}")
    # quick omega audit: how many (i, l) pairs have nonzero omega?
    nz = 0
    for i in inst.P:
        for l in inst.R:
            if inst.omega(l, i) > 0:
                nz += 1
    print(f"  nonzero omega(i, l) pairs: {nz} / {len(inst.P) * len(inst.R)}")
