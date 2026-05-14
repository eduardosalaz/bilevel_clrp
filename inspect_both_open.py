from instance import toy_instance
from bilevel import optimistic_subfront, follower_optimum

inst = toy_instance()
x = {100: 1, 101: 1}
print("f* =", follower_optimum(inst, x))
print("Optimistic sub-front when BOTH centers open:")
print(f"{'F1':>10}  {'F2':>10}  routes")
for s in optimistic_subfront(inst, x, n_steps=8):
    print(f"{s.F1:>10.2f}  {s.F2:>10.2f}  {s.routes}")
