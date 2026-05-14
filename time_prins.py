"""Time the F2-min and F1-min single-level solves on prins-20-5-1."""
import time
from prodhon import prins_20_5_1
from single_level import solve_F1, solve_F2

inst = prins_20_5_1()
print(f"Instance: {inst.name}  |P|={len(inst.P)} |R|={len(inst.R)} |V|={len(inst.V)}")

t0 = time.perf_counter()
s2 = solve_F2(inst)
t2 = time.perf_counter() - t0
print(f"min F2: F1={s2.F1:.2f} F2={s2.F2:.2f} open={s2.open_centers}  ({t2:.1f}s)")

t0 = time.perf_counter()
s1 = solve_F1(inst)
t1 = time.perf_counter() - t0
print(f"min F1: F1={s1.F1:.2f} F2={s1.F2:.2f} open={s1.open_centers}  ({t1:.1f}s)")
