"""Run the reference pilot (must pass) and the 8 cheats (must fail) through HUD's local runner. No key needed.

    python check.py [out.json]
"""
import os
os.environ.setdefault("HUD_TELEMETRY_ENABLED", "0")
os.environ.setdefault("HUD_CLI_ANALYTICS_ENABLED", "0")
import asyncio
import json
import sys
import time
from pathlib import Path

from agents import Cheat, ReferencePilot
from hud import Taskset
from hud.runtime import SubprocessRuntime
from mission.pilots import CHEATS

HERE = Path(__file__).parent


async def main():
    ts = Taskset.from_file(str(HERE / "tasks.py"))
    rt = SubprocessRuntime(str(HERE / "env.py"))
    out = {}
    for name, agent in [("Reference pilot", ReferencePilot())] + [(c, Cheat(c)) for c in CHEATS]:
        t0 = time.time()
        job = await ts.run(agent, runtime=rt, max_concurrent=5)
        out[name] = [{"slug": t.slug, "status": t.status, "reward": t.reward, "why": t.grade.content,
                      "error": t.grade.is_error, "info": t.grade.info} for t in job.traces]
        print(f"{name:20s} passed {sum(r['reward'] == 1 for r in out[name])}/{len(out[name])}  errors "
              f"{sum(r['status'] != 'completed' for r in out[name])}  {time.time() - t0:.1f} s  {out[name][0]['why']}", flush=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out))
    counts = len(CHEATS) == 8 and all(len(runs) == 10 for runs in out.values())
    fooled = sum(r["reward"] == 1 for c in CHEATS for r in out[c])
    print(f"reference pilot {sum(r['reward'] == 1 for r in out['Reference pilot'])}/10, cheats {fooled}/{sum(len(out[c]) for c in CHEATS)}")
    ok = counts and all(r["reward"] == 1 for r in out["Reference pilot"]) and all(
        r["reward"] == 0 and r["status"] == "completed" for c in CHEATS for r in out[c])
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
