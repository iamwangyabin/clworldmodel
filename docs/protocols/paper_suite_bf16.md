# PaperSuite-v3-bf16

The 2026-12-23 pilot revision changes compute precision for all eight methods
across Atari, CoinRun and COOM. It inherits [PaperSuite-v3](paper_suite_v2.md)
including courses, seeds, preprocessing, task isolation, optimizer settings,
update counts, evaluation schedule and replay byte budgets.

Use `--compute-dtype bfloat16` with the suite runner and smoke auditor.
CUDA, HIP or MUSA support is required. Eligible kernels use automatic mixed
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

## HIP hardware validation

On a HIP build of PyTorch, the device API and tensor device type are still
`cuda`. See [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html).
The launcher records `accelerator_backend=hip`, HIP build and driver API
versions, device properties, scheduler and visibility metadata in the run
manifest. The smoke auditor labels this backend separately. The existing
allocator counter `peak_cuda_bytes` is the PyTorch API counter and is
reported as `peak_hip_bytes` for this backend.

Use the center's DTK PyTorch wheel and matching modules in a dedicated
Python 3.10 environment. Keep the pinned benchmark dependencies in their
respective environments. Request exactly one visible accelerator. Check
BF16 matrix multiplication and convolution on the allocated device before
launching the smoke profile with `--device cuda --compute-dtype bfloat16`.
Require real BF16 output evidence for the world model, actor and critic,
the existing evaluation checks, a complete manifest and a clean synchronized
commit. In a disconnected Slurm environment, the authenticated SCNet file
manager can also relay the Git bundle described in the v3 protocol. Verify
the transferred digest and observe the same ten-minute freshness limit
from the GitHub fetch. Keep results separate by accelerator and wheel
version. No training, replay, routing or evaluation budgets change here.

On the Wuzhen Z100SM, DTK 24.04.1 with the center's PyTorch 2.1.0 build
passed BF16 convolution and matrix multiplication. Atari AWM smoke job
52324455 on commit 463c035 then failed during collection because the fused
GRU cell has no BF16 implementation. Retain the failed log separately.
On HIP BF16 runs with the Dreamer RSSM, use the
[PyTorch GRUCell equations](https://docs.pytorch.org/docs/main/generated/torch.nn.GRUCell.html)
with two autocast projections, FP32 bias and gate arithmetic, and output
in the projection dtype. Record this as `hip_gru=unfused-gru-v1`. The module
retains the original parameter objects, initialization, optimizer references
and snapshot keys. The same factory constructs evaluation agents. Fusion and
rounding may differ from CUDA. Keep these runs labeled by backend. PWM has
no RSSM cell. The CUDA and MUSA paths are unchanged.

Atari AWM smoke job 52324870 on 75e8d3c reached the first encoder and
failed in MIOpen. Fixed-input job 52324971 tested the four 4×4 stride-2
convolution and transpose-convolution pairs on the same accelerator model.
All eight channels-last inputs failed and all eight contiguous NCHW inputs
passed forward and backward. For HIP BF16 only, materialize contiguous
inputs at each convolution and record `hip_conv_layout=contiguous-nchw`.
The transient copy can increase peak memory. Images, tensor shapes, replay
and the saved parameter layout are unchanged.
