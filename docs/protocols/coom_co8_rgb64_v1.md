# COOM-CO8-RGB64-v1

2026-12-22. Environment interface for the third benchmark. The eight-task
training adapter now uses [PaperSuite-v3](paper_suite_v2.md). The v1 execution record below preserves the initial integration.

## Course and observations

The [COOM paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/d61d9f4fe4357296cb658795fd7999f0-Paper-Datasets_and_Benchmarks.pdf)
introduces cross-objective and cross-domain sequences. Use the
[CO8 order](https://github.com/TTomilin/COOM/blob/7929801176c6e2e036c7c1c7dd6ce9b84a9d1f3e/COOM/utils/config.py#L79-L123)
once, with the `default` variant throughout. The fourth button follows each
scenario's `conf.cfg`.

| Index | Scenario | Fourth button |
|---:|---|---|
| 0 | pitfall | JUMP |
| 1 | arms_dealer | SPEED |
| 2 | hide_and_seek | SPEED |
| 3 | floor_is_lava | SPEED |
| 4 | chainsaw | ATTACK |
| 5 | raise_the_roof | USE |
| 6 | run_and_gun | ATTACK |
| 7 | health_gathering | SPEED |

- [Actions](https://github.com/TTomilin/COOM/blob/7929801176c6e2e036c7c1c7dd6ce9b84a9d1f3e/COOM/env/builder.py#L158-L180)
  use one scalar `Discrete(12)` index. Iterate turn (none, right, left),
  forward (off, on), fourth button (off, on), last dimension fastest.
  The world model, actor and replay must encode the same executed index.
- The [adapter](../../src/clworldmodel/reference/coom.py) takes a single
  120×160 HWC RGB frame and resizes to 64×64×3 uint8 via OpenCV
  `INTER_LINEAR`. Upstream defaults include 84×84, rescaling, normalization
  and a stack of four frames. This variant omits those transforms so the
  router receives one new frame per observation. Report this change alongside
  any comparison with the paper.
- Use the upstream dense reward wrappers and record unscaled episode returns.
  Both training and evaluation use `render=False`, `test_only=False` and
  skip 4. Either flag would change the resolution and set skip to 1.
  Count decisions separately from the difference in episode tics around
  each action, including shorter terminal actions.
- Keep [upstream termination](https://github.com/TTomilin/COOM/blob/7929801176c6e2e036c7c1c7dd6ce9b84a9d1f3e/COOM/env/scenario.py#L160-L230),
  including timeout as termination. A missing terminal state has a float32
  zero image, which the adapter converts to uint8 zeros. Require an explicit
  reset before another action. Keep this terminal frame separate from the
  next reset frame.

## Installation and offline preflight

Use a dedicated Python 3.10 virtual environment outside the project.
Atari requires Gymnasium 1.1.1, while this COOM revision pins 0.28.1 and
imports Gym in its reward wrappers. An ordinary wheel built from the pinned
checkout omitted the maps and configs. The editable Git dependency in
[requirements/coom.txt](../../requirements/coom.txt) retains those files.
The [upstream license](https://github.com/TTomilin/COOM/blob/7929801176c6e2e036c7c1c7dd6ce9b84a9d1f3e/LICENSE.txt)
and assets stay in the external checkout.

Run from the repository root. The checks below use no game engine.

```bash
python3.10 -m venv "$HOME/.venvs/clwm-coom"
source "$HOME/.venvs/clwm-coom/bin/activate"
python -m pip install -r requirements/coom.txt
python -m clworldmodel.reference.coom
python -m unittest discover -s tests -p 'test_coom_co8.py' -v
```

The inspection command checks the exact upstream Git revision, tracked
changes under `COOM/`, action count and asset presence. Save the resulting
JSON including all 16 SHA-256 values, plus each worker's `CO8Task.resolved()`,
in the future run manifest. The tests use the upstream constructors and
reward wrappers with a mocked DoomGame, synthetic frames and fixed counters.
Real training and independent evaluation are covered by the
[three-suite execution protocol](paper_suite_v2.md).

## PaperSuite-v1 training integration

The user selected the eight-method comparison. The initial implementation
uses the vendored DreamerV3 and ARROW-50 optimizers with one explicitly
reset worker per task. Stored columns are post-action RGB, executed one-hot
action, dense reward, continuation and a mask for the first action after reset.
Keep evaluation outside training. The scheduler closes a worker at the end of
its exact task budget without appending a fake reset transition.

Run `python scripts/run_paper_suite.py --suite coom --method arrow --profile verify --output runs/coom-verify`
from a clean pushed checkout. Both smoke profiles take two blocks of eight
decisions per task with one real world model and one imagined actor-critic
update per block, reduced widths and 32 replay slots of length eight.
Evaluate all seen tasks at each boundary with independent workers and seeds.
`smoke` caps episodes at eight decisions and records censoring. `verify`
uses natural episode endings and saves a final inference-only snapshot.

The separately named pilot preset uses the [upstream scheduler's](https://github.com/TTomilin/COOM/blob/7929801176c6e2e036c7c1c7dd6ce9b84a9d1f3e/COOM/env/continual.py#L25-L111)
200,000 decisions per task in 25 blocks of 8,000 decisions with 64-step
trajectories and 8,192 slots. Each block has 488 online model and 391 base
actor-critic updates. This avoids rounding a task up to the next 16,384
decisions. This pilot is pending review for formal comparisons. No training
resume is claimed. Keep raw returns and clipped COOM success separate.
