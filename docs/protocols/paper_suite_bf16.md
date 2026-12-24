# PaperSuite-v3-bf16

The 2026-12-23 pilot revision changes compute precision for all eight methods
across Atari, CoinRun and COOM. It inherits [PaperSuite-v3](paper_suite_v2.md)
including courses, seeds, preprocessing, task isolation, optimizer settings,
update counts, evaluation schedule and replay byte budgets.

Use `--compute-dtype bfloat16` with the suite runner and smoke auditor.
CUDA or MUSA support is required. Eligible kernels use automatic mixed
precision during collection, model and controller learning, planning and
evaluation. Parameters, Adam state and gradient accumulation on parameters
stay FP32. There is no loss scaler. Probability and value reductions retain
explicit FP32 conversions. Replay images remain uint8. Each first training
block records one gradient-bearing BF16 output from each of the world model,
actor and critic in `precision.json`. Missing evidence fails the run.

The resolved protocol is `PaperSuite-v3-bf16-{suite}-{profile}`. Preserve the
matching precision on inference reload. A changed precision may change
sampled trajectories, decisions and returns. Report precision and backend by
run when reusing FP32 evidence. Preserve completed FP32 results and interrupted
logs separately. A replacement starts its original seed from zero and never
combines update counters or evaluation data with the interrupted attempt.

## PaperSuite-v3-bf16-wmguard1 recovery pilots

On 2026-12-24 the first MUSA BF16 attempts at Atari ER S0, CoinRun ER
S0/S1/S2 and CoinRun EWC S1 had stopped after 199, 200, 90, 239 and
126 complete blocks respectively. All five stopped in the strict world
model L2 norm check. Those attempts did not save individual gradients.
On a fixed 512 by 512 FP32 gradient filled with 1e17, S4000 torch 2.11
reported an infinite norm while the CPU double norm was about 5.12e19.
The test demonstrates a possible failure mode. It does not identify the
cause of each original failure. Archive the failed runs and exclude their
partial training and evaluation from the new runs.

Use `--wm-grad-guard --compute-dtype bfloat16 --device musa` for the
five replacements. The flag is restricted to ER and EWC, and defaults
off. Keep the original seeds, replay, task sequence, observation handling,
training and evaluation budgets, Adam setup and global gradient limit
of 1000. Maintain a distinct manifest and report the recovery variant
by seed. An unchanged BF16 backward and native clipping are the fast path.

* If the norm check rejects finite gradients, compute the global L2 norm
  and clipping coefficient in CPU float64 on the same gradients. Cast
  the clipped values back to parameter dtype and verify again on device.
* For a non-finite loss or individual gradient, discard that backward
  before Adam. Retry the identical minibatch once in float32. Restore
  NumPy and CPU and MUSA torch generators for the same ER memory selection
  and stochastic draws, then restore the post-attempt generator states.
  Use a backward multiplier of 2^-32 for this retry only, undoing it in
  float64 when computing the original global clipping coefficient.
  Stop on a second invalid result. No clipping check is disabled.
* Record extra computations in `wm_guard.jsonl` on exceptional updates.
  `updates.jsonl` and the final summary record cumulative accepted
  updates, wide norm fallbacks and retries. Only a finite, accepted
  gradient reaches a single optimizer step. No extra data collection,
  evaluation or optimizer steps are permitted.

The fleet's `--wm-guard-retry` mode requires the original failed
placement and exit record under `attempts/<unit>/attempt1`, and an
explicit replacement revision and lane in the plan. It verifies the
new upstream separately, runs a complete smoke before the pilot, and
validates the BF16 evidence, update counts and evaluation budget.
