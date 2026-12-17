"""Ten seeded tasks. The start state, the side pad B is on and its distance (100 to 160 m) come from the seed."""
from env import two_pad_hop

SEEDS = range(9000, 9010)
tasks = []
for s in SEEDS:
    t = two_pad_hop(seed=s)
    t.slug = f"two-pad-hop-{s}"
    tasks.append(t)
