# Two Pad Hop

Two Pad Hop is a small simulated rocket mission I wrote for testing agents. The rocket starts 300 to 400 m up with 30% fuel. The agent has to land on pad A, refuel, fly over a 20 m ridge and land on pad B, which is 100 to 160 m away. It has 100 turns of one second each.

This repo packages it as an environment for HUD's open source SDK (`hud` 0.6.25 on PyPI). Everything below runs on your own machine. You do not need a HUD account or an API key.

## Tools

The agent plays through three MCP tools:

| tool | what it does |
|---|---|
| `fly(throttle, tilt_deg)` | holds a throttle and a target tilt for one turn |
| `refuel()` | fills the tank, only while landed on pad A, takes one turn |
| `observe()` | reads the instruments, takes no turn |

## Grading

The environment records every action itself, so the agent cannot edit the record through its tools. At the end the grader rebuilds the start state from the seed, flies the recorded actions again and checks that the rocket:

1. landed on pad A
2. refuelled there
3. took off again
4. reached the height of the ridge
5. was above the ridge height when it crossed the midpoint between the pads
6. landed on pad B within the turn limit

The reward is 1 if every check holds and 0 otherwise. If the agent hands in a flight log as its answer, a log that does not match the record also fails.

Check 5 is there because of a cheat I found. My earlier grader only asked the rocket to reach 20 m at some point after refuelling. A policy could jump straight up over pad A, come back down, and skim along the ground to pad B. It passes every other check, and only the height at the ridge stops it.

## Run the checks

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
uv pip install -r pyproject.toml
uv run --no-project python check.py
```

This flies a scripted reference pilot, which must pass all 10 tasks, and 8 cheating policies, which must fail all 10. It took about a minute on my Mac M2. It ends with `OK` and exit code 0 if everything holds. The SDK prints some warnings along the way, which you can ignore.

## Results

| run | passed | where it ran |
|---|---|---|
| scripted reference pilot | 10/10 | Mac M2, `check.py` |
| 8 cheating policies, 10 tasks each | 0/80 | Mac M2, `check.py` |
| Qwen3 8B, thinking off, 3 attempts per task | 0/30 | my earlier run on a Modal L4 |

Qwen3 8B used the tools correctly but set the throttle to 0.25, the lowest running value, on every turn, and crashed after 11 to 13 turns. Its three attempts at each task were nearly the same, so treat this as closer to 10 results than 30.

## Try a model

`agents.py` has a tool calling loop for any OpenAI compatible server. For example, with vLLM running on a GPU machine:

```bash
vllm serve Qwen/Qwen3-8B --enable-auto-tool-choice --tool-call-parser hermes
```

```python
import asyncio
from agents import ToolCallingModel
from hud import Taskset
from hud.runtime import SubprocessRuntime

agent = ToolCallingModel("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B",
                         extra={"chat_template_kwargs": {"enable_thinking": False}})
job = asyncio.run(Taskset.from_file("tasks.py").run(agent, runtime=SubprocessRuntime("env.py"), group=3))
print(job.reward)
```

Set `HUD_TELEMETRY_ENABLED=0` if you want to keep runs fully local. `check.py` already does this.

## Files

| file | what it is |
|---|---|
| `env.py` | the HUD environment: tools, task template, grade |
| `tasks.py` | the 10 seeded tasks |
| `mission/` | physics, game, prompt, grader, reference pilot and the 8 cheats |
| `agents.py` | agents that fly through the tools |
| `check.py` | the checks above |

## Limitations

* I have not built the Docker image. `Dockerfile.hud` is a starting point and is untested.
* Deploying, syncing tasks and hosted runs need a HUD API key. I have not tried them.
* It is pinned to `hud` 0.6.25. `agents.py` uses a call that the SDK says will be removed in 0.7.
* I wrote the 8 cheats myself, so there may be others that get through.
* The reward is all or nothing, so a weak model gets no learning signal.
* Each environment process handles one mission. `SubprocessRuntime` starts a new one for every run.

## License

MIT, see [LICENSE](LICENSE).
