# Observation Gap — prospective protocol

17 December 2026. Freeze this protocol, cohort, data hashes and reviewed algorithm before any training or scored natural-data comparison. The paper explicitly proposes missing-sample handling as future work. A masked residual is an established missing-data likelihood technique, not a claimed new algorithm.

## Question and data

Can observation-aware inference improve predictions for deliberately hidden bins of held-out neural trials, compared with treating those bins as observations filled by interpolation?

Use all 39 released biological dopamine-spiking files (8,638 trials) from data DOI10.17632/rzfyr2886h.1, plus the released40-neuron/50-trial dopamine simulation as a separate secondary cohort. These are actual released inputs, not authored study fixtures. The biological release is smaller than the paper's40-neuron/8,786-trial cohort; do not invent the missing data or claim complete paper-table reproduction. The other acquired simulation archives are outside the scored cohort.

Restricted torch loading must pass; no unsafe pickle fallback. All chosen cohort files pass `weights_only=True`. Inputs have fractional spike counts y = 1-ms raster sums divided by25, with124bins of25ms per trial. The supplied baseline a equals the logit of the first40bins' mean, floored at.001. Keep those40bins fully observed in every mask. The onset can be inbin39because of source preprocessing's one-sample offset; that bin remains observed. Event support is given, with at most one occurrence per channel, and held fixed. This study estimates amplitudes/rates with known onset support; it does NOT test event detection, unknown-support inference, or causal latent interpretation.

COHORT.json freezes per-source-file hash-ordered60/20/20 training/validation/test splits. For simulation, a trial goes wholly into one split across all40neurons; do not split a shared trial's neurons between train and test. No test outcome-based filtering. Model kernels are shared across the39biologicalfiles; the simulation gets a separate model. Test masks are shared across model seeds and policies. They remove exactlyround(84*fraction)bins from postbaselinebins40..123 atfractions.2,.4,.6, either uniformly without replacement or as one contiguous block. These are artificial observation gaps, not naturally recorded dropout labels.

## Source implementation and adaptation

Author code pinned23a34f40b122c3ccf3715995f0dd19fcbbcb46a2, MIT. Use the reviewed `dopamine_spiking_eshel_uchida_config.yaml` known-support subcase:3nonnegative unit-norm kernels oflength24, signed code amplitudes, zero sparse penalty, no group/Q/top-k penalty, fixed supplied baseline, binomial observation model, FISTA100iterations,step.1. The code122/kernel011variant is NOT the chosen configuration. This is a bounded adaptation, not the entire DUNL framework.

The dense known-support encoder represents only the at-most-three active coefficients instead of all101timepositions. It is algebraically the same restricted encoder. Authored12-trial fixtures compared both ISTA100 and FISTA100 forward logits and kernel-training gradients with the unmodified author model: forward differences zero, gradient differences below1e-10. First FISTA parity failed because the author explicitly casts momentum tofloat32; preserve that failure and the correction matching source momentum. Do not relax the tolerance. The actual study uses float64CPU arithmetic with source-compatiblefloat32momentum, not originalGPU/float32 training. This numerical difference must remain explicit.

## Frozen training

Two datasets times three initialization seeds20261217/18/19 = six fits. Random-normal kernels projected to nonnegative unit norm. Train15epochs, batchsize32, per-file sequential traversal in sorted source order, independently seeded training-only shuffles each epoch; simulation batches contain all40neurons of each selected trial, flattened only after selection. Adam lr.01,eps.001,weightdecay0; no smoother or latent penalty. Full backpropagation through100unrollings. Project nonnegative/unitnorm after each optimizer update. This follows the reviewed configuration's15epochs but adds strict trial holdouts and deterministic ordering. No validation-driven early stopping or test-driven tuning; final epoch is the registered checkpoint. Validation loss is a diagnostic only and must not select a replacement run.

Stop and preserve on nonfinite values or an implementation failure. Do not restart completed fits because an observation call times out. Save completed checkpoints and first outputs. No paid API or model download. CPU only; no MPS/GPU load. Do not claim a fresh author-pipeline reproduction or runtime speedup from this implementation adaptation.

## Inference policies

All use the same frozen learned kernels, known support and observed baseline. Each test trial has six masks.

1. `masked100`: FISTA100, residual multiplied by the observation mask. Fill value in hidden positions cannot affect the update.
2. `interpolate100`: interpolate fractional counts linearly using only observed bins; endpoint extrapolation uses the nearest observed value. Treat all filled bins as observed, then ordinary FISTA100. This is the primary strong imputation control.
3. `baseline100`: fill hidden bins with sigmoid(a), then ordinary FISTA100.
4. `zero100`: fill hidden bins with0, then ordinary FISTA100.
5. `masked1000`: same masked inference with1000iterations as a higher-compute convergence reference. Do not present this as cost-matched.
6. `full100`: ordinary FISTA100 on complete test observations, reused across masks. This has access to the hidden bins and is an information-rich reference, NOT a feasible missing-data competitor or a guaranteed optimum.

No training at test time. No hidden targets in interpolation, mask inference or baseline. A fully obscured or rank-deficient event response may not be identifiable; report observed-design rank and smallest singular values. Do not treat an unidentifiable amplitude as recovered. Reconstruction predictions remain evaluable but do not certify latent meaning.

## Primary and secondary outcomes

Primary: `masked100` minus `interpolate100` mean binomial cross-entropy on hidden bins in the biological `block_40` condition. Negative difference is better. Compute stable softplus(z)-y*z; counts are fractions, so this is per1-ms Bernoulli cross-entropy up to a constant scaling by25, NOT full binomial count log probability. Within each neuron file, average hidden bins and test trials per seed; then average the3seeds and take an equal-file mean over39files. Do not weight files by trial count or treat seeds as independent biological replicates.

Report all six conditions/policies, each file's paired difference, wins/ties/losses (tolerance1e-12), full-observation reference, masked100vs1000 gap, hidden-bin MSE and observed-bin cross-entropy as secondary diagnostics. Simulation outcomes are separate, with40equal-neuron means; do not pool them with biology. Its true-rate field is absent from the chosen trainready tensor; do not claim latent or ground-truth rate recovery. Signed code/kernels may remain nonidentifiable even with good reconstruction.

Provide a descriptive95%paired bootstrap interval over39file-level differences,20,000draws,seed20261217. File/animal independence is not established; no population or animal-level confidence claim. Keep zero or negative findings. No method/metric/threshold switch, mask redraw, cohort removal or rerun for a positive result.

## Independent validation and application

Independently reconstruct input fractions and baseline values from rasters, splits/masks and leakage boundaries, decoded rates, per-trial metrics and aggregate arithmetic. Verify selected saved inference cases against a separate NumPy implementation and finite-difference masked gradients. Retain full original outputs and all first failures. A shared Torch/kernel model is not fully independent scientific replication; state exactly which calculations were reimplemented.

The application should show observed/missing bins, reconstruction and control traces, residuals, rank limitations and real trial review/export. Distinguish actual biological data from simulation, synthetic missingness from real artifacts, and reconstruction from mechanism recovery. Concise opening, meaningful graphs and finite explanations; native browser QA and checksum/failure recovery before publication. Public dataset reuse follows CC BY4.0 with DOI/author attribution; author code adaptations retain MIT notices. SourcePDF/contactauthorities/intake/privateQA stay outside the public snapshot. Publish from a separate curated publications directory; verify exact-headCI, actualPagesartifact and every hosted runtime body. Update tracker and unsent draft only with achieved evidence. No Gmail or outreach writes. Lab's Fall2027PhD restriction remains explicit privately.
