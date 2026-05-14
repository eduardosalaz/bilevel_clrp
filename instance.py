"""Instance data for the bi-level CLRP with obnoxious effects (Ma et al. 2021).

Notation choices that depart from the paper (and the reasons):
- F1 uses z_il (allocation), not the undefined "x_il". The most defensible reading
  of eq. (1).
- Vehicle load C^k_{ij} on arc (i,j) = load AFTER picking up at i. Flow
  conservation at generation node i:  out - in = q_i  (paper has the sign
  inverted; we use the standard pickup-VRP convention).
- Recycling-center handling cost A_l applies to total waste arriving at l, which
  by constraint (14) equals sum_i q_i z_il. We collapse it to that closed form
  to avoid the ambiguous index in the paper's term A_l C^k_{ij} y_{ijk}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class Instance:
    name: str
    # Sets (as index ranges)
    P: list[int]              # waste generation node indices
    R: list[int]              # candidate recycling-center indices
    V: list[int]              # vehicle indices
    # Coordinates
    coord: dict[int, tuple[float, float]]   # node id -> (x, y)
    # Generation node parameters
    q: dict[int, float]       # waste generated at i in P
    p: dict[int, float]       # population around i in P
    # Recycling-center parameters
    Q: dict[int, float]       # capacity at l in R
    L: dict[int, float]       # current operating load (used as scaling in F1)
    F_R: dict[int, float]     # fixed opening cost
    A: dict[int, float]       # unit handling cost
    K: dict[int, int]         # max vehicles operating from l
    # Obnoxious-effect parameters (per center)
    M: dict[int, float]       # full-capacity penalty cost when at distance < d_l1
    m: dict[int, float]       # decay rate
    d1: dict[int, float]      # inner threshold (full penalty inside)
    d2: dict[int, float]      # outer threshold (zero penalty outside)
    # Vehicles
    C_cap: dict[int, float]   # capacity of vehicle k
    F_V: dict[int, float]     # fixed cost of using vehicle k
    h_unit: float = 1.0       # per-distance traveling cost multiplier
    # Wind: angle in radians, measured from east (standard math convention).
    # The paper takes theta_ij as the angle between wind direction and the
    # straight line from center l to node i. We compute it from a global wind
    # direction below.
    wind_angle_rad: float = 0.0

    @property
    def N(self) -> list[int]:
        return self.P + self.R

    def euclid(self, i: int, j: int) -> float:
        xi, yi = self.coord[i]
        xj, yj = self.coord[j]
        return math.hypot(xi - xj, yi - yj)

    def angle_to_wind(self, l: int, i: int) -> float:
        """Unsigned angle (radians) in [0, pi] between the wind vector and the
        segment from center l to node i."""
        xl, yl = self.coord[l]
        xi, yi = self.coord[i]
        seg_angle = math.atan2(yi - yl, xi - xl)
        diff = abs(seg_angle - self.wind_angle_rad)
        return min(diff, 2 * math.pi - diff)

    def omega(self, l: int, i: int) -> float:
        """Distance-penalty parameter omega_il(d_il).

        The paper's piecewise definition is M_l for d <= d1, M_l - m_l d/cos(theta)
        in the band [d1, d2], and 0 beyond d2. Two physical fixes:
        (a) when wind blows away from the node (cos theta <= 0) we set omega = 0,
            since the angle in the paper is asserted in [0, 90 deg] but is silent
            about what happens beyond;
        (b) clamp omega to [0, M_l] to suppress the cos -> 0 blow-up at theta = 90 deg.
        """
        d = self.euclid(l, i)
        if d <= self.d1[l]:
            return self.M[l]
        if d >= self.d2[l]:
            return 0.0
        theta = self.angle_to_wind(l, i)
        c = math.cos(theta)
        if c <= 1e-6:
            return 0.0
        val = self.M[l] - self.m[l] * d / c
        return max(0.0, min(self.M[l], val))


def toy_instance(seed: int = 0) -> Instance:
    """Tiny 5-generation-node, 2-candidate-center instance.

    Layout (axes in km, wind blowing east):

        gen3 (3,4)            gen4 (7,4)
                  R0 (4,2)           R1 (8,2)
        gen0 (1,1)   gen1 (5,1)   gen2 (9,1)

    Center R0 sits between three nodes (cheap routing, but downwind of gen3,4).
    Center R1 sits to the east (further from gen0,1,3 but downwind of nothing
    populated).
    """
    P = [0, 1, 2, 3, 4]
    R = [100, 101]            # using offset ids so P and R never overlap
    V = [0, 1]
    coord = {
        0: (1.0, 1.0),
        1: (5.0, 1.0),
        2: (9.0, 1.0),
        3: (3.0, 4.0),
        4: (7.0, 4.0),
        100: (4.0, 2.0),
        101: (8.0, 2.0),
    }
    q = {0: 5.0, 1: 4.0, 2: 6.0, 3: 3.0, 4: 4.0}
    p = {0: 200.0, 1: 150.0, 2: 100.0, 3: 300.0, 4: 250.0}  # population

    # Capacity each center is large enough to serve all 22 demand on its own,
    # so the leader has 3 feasible decisions: open R0, open R1, or open both.
    Q = {100: 25.0, 101: 25.0}
    L = {100: 16.0, 101: 16.0}      # equal utilization, isolates the omega effect
    F_R = {100: 50.0, 101: 60.0}    # R0 a bit cheaper to open
    A = {100: 1.0, 101: 1.2}
    K = {100: 2, 101: 2}

    # Obnoxious-effect parameters: same shape per center, but R0 has higher
    # peak penalty because it sits inside the populated cluster.
    M = {100: 100.0, 101: 80.0}
    m = {100: 20.0, 101: 20.0}
    d1 = {100: 0.5, 101: 0.5}
    d2 = {100: 5.0, 101: 5.0}

    C_cap = {0: 12.0, 1: 12.0}
    F_V = {0: 10.0, 1: 10.0}

    return Instance(
        name="toy5",
        P=P, R=R, V=V, coord=coord,
        q=q, p=p, Q=Q, L=L, F_R=F_R, A=A, K=K,
        M=M, m=m, d1=d1, d2=d2,
        C_cap=C_cap, F_V=F_V, h_unit=1.0,
        wind_angle_rad=0.0,  # wind blowing east
    )


if __name__ == "__main__":
    inst = toy_instance()
    print(f"Instance {inst.name}: |P|={len(inst.P)} |R|={len(inst.R)} |V|={len(inst.V)}")
    print(f"Total demand: {sum(inst.q.values())}, total capacity: {sum(inst.Q.values())}")
    print(f"Vehicle capacity total: {sum(inst.C_cap.values())}")
    print()
    print("Distances (gen -> center):")
    for i in inst.P:
        for l in inst.R:
            d = inst.euclid(i, l)
            w = inst.omega(l, i)
            print(f"  gen{i} -> R{l}: d={d:.2f}, omega={w:.2f}")
