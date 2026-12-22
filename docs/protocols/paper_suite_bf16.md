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
