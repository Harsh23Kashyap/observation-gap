# Observation Gap — saved findings

Six frozen CPU fits completed without outcome-driven reruns. The independent NumPy checker reconstructed all 231,552 metric rows and replayed 8,640 selected inference cases (maximum logit difference 6.47e-13). It did not independently retrain the models or validate biological interpretation.

The registered primary comparison uses biological block gaps hiding 40% of postbaseline bins, equal means across seeds and then 39 released neuron files. Masked100 hidden-bin cross-entropy was 0.04276530 versus interpolation100 0.04369576: difference −0.00093046, descriptive file-bootstrap interval [−0.00112166, −0.00074499]. Masking won in 37 files and lost in two.

This is not superiority over every control. Baseline filling was slightly better on the same biological aggregate (0.04275774). The higher-compute masked1000 reference was worse (0.06009317), so additional iterations must not be described as an accuracy guarantee. Full100 sees the hidden targets and is an information-rich reference, not a feasible missing-data method.

The separate simulation comparison was −0.00008926 with descriptive interval [−0.00018056, +0.00000666]; 25 neuron wins and 15 losses. It does not establish a clear improvement. The simulation's latent true-rate field is absent from the selected released tensor.

These are deliberately masked bins in real released inputs, not natural dropout annotations. Known event support is supplied; this is not event detection or proof of causal mechanism recovery. File/animal independence is not established. The released biological cohort has 39 files/8,638 trials rather than the paper's 40/8,786. The paper itself proposes missing-sample handling; the masked likelihood is not claimed as a novel algorithm. Numerical training is an explicitly bounded CPU float64 adaptation with source-compatible float32 FISTA momentum.

All six policies and conditions, including negative controls, remain in analysis/aggregate.json and the saved per-trial predictions. No public website, repository or outreach has been completed for this project yet.
