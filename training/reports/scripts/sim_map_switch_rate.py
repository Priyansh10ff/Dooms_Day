"""Share of episodes whose map differs from the same env's previous episode, under the
official run's curriculum (PLR config, train-all-b3), with no engines. Diagnostic only.
python -m reports.scripts.sim_map_switch_rate [--envs 32] [--episodes 4000] [--success 0.1]"""
import argparse, random
from official.run import build_scheduler
ap = argparse.ArgumentParser(); ap.add_argument("--envs", type=int, default=32)
ap.add_argument("--episodes", type=int, default=4000); ap.add_argument("--success", type=float, default=0.1)
ap.add_argument("--config", default="curriculum/config_mixed_plr.json")
ns = ap.parse_args()
sch = build_scheduler(ns.config, "train-all-b3", 0)
rng = random.Random(0)
cur = [sch.next_episode() for _ in range(ns.envs)]
switch = same = 0
for _ in range(ns.episodes):
    i = rng.randrange(ns.envs)
    sch.record(cur[i], rng.random() < ns.success)
    nxt = sch.next_episode()
    if nxt.lump == cur[i].lump: same += 1
    else: switch += 1
    cur[i] = nxt
print(f"map_order={sch.map_order} stage={sch.stage} episodes={ns.episodes} switch_share={switch/(switch+same):.4f}")
