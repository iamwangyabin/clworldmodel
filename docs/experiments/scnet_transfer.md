# Wuzhen pilot handoff

The source plan preserves the original ownership and seed. A transfer
overrides just one pending unit. Run the controller with `reserve-scnet`,
`--host 3090`, the absolute campaign `--root` and the chosen `--unit`.
The controller claims the same exclusive job directory as the worker and
records both assignments in `scnet-transfer.json`. A local launch cannot
overwrite that directory. Check that the live queue reports `transferred`
before submitting the destination job. This state counts neither as a
successful run nor as a failed method. Other seeds remain eligible.

Only use the validated HIP training revision, a fresh GitHub relay, the
matching BF16 smoke and the original pilot seed and budgets. Record the
Slurm job ID and outcome against the transferred unit. Preserve failed
attempts. Do not restore local ownership unless the destination is known
to have no active or completed run. A transfer never changes a running
job, reassigns historical evidence or adds an experimental seed.
