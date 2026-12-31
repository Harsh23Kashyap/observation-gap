# Observation Gap

[Study website](https://harsh23kashyap.github.io/observation-gap/)

A missing-observation review desk inspired by DUNL's neural deconvolution work. It compares masked inference with interpolation, baseline filling and zero filling on held-out released dopamine recordings, using frozen learned kernels and supplied event support.

The biological registered 40% block-gap comparison favors masking over interpolation in37of39files, but baseline filling narrowly wins the aggregate. The separate simulation interval includeszero. More masked iterations perform worse. See [FINDINGS.md](FINDINGS.md) for exact values and interpretation limits.

## What is here

- `PROTOCOL.md` and `COHORT.json`: prospective comparisons, hash-bound splits and masks.
- `analysis/checkpoints/` and `analysis/predictions/`: all six fits' saved checkpoints and trial-level predictions.
- `analysis/aggregate.json`: all conditions and policies, including negative comparisons.
- `scripts/`: collection, independent NumPy replay, aggregation and deterministic website projection.
- `site/`:474sampled trial views, waveform controls, residuals, identifiability diagnostics, review notes and memo export. Full-cohort results are separate from this fixed display sample.
- `SCIENTIFIC_SEALS.json`: hashes preserving the original scientific record.

## Check saved results and serve the application

Use Python3.12+ and NumPy2.2+:

```
python -m pip install numpy
python scripts/check_saved.py
python scripts/build_site.py
python -m http.server 8000 --directory _site
```

Open http://localhost:8000. CI verifies saved evidence and builds the site; it does not retrain or establish biological interpretation.

## Fresh scientific execution

Collection uses PyTorch, NumPy and CPU only. Source/configuration receipts pin author code commit23a34f40b122c3ccf3715995f0dd19fcbbcb46a2. The released inputs are CC BY4.0, DOI10.17632/rzfyr2886h.1; selected original archives are in`data/archives/`. Extract them under`data/released/`without flattening paths, verify DATA_RECEIPTS.json and COHORT.json, and use restricted tensor loading. Source/model files needed for the author-parity fixture must be obtained at the pinned revision and paths listed in AUTHOR_SOURCE_RECEIPTS.json. Do not replace them with current upstream code.

`run_study.py` deliberately refuses an existing`analysis/`directory. For a fresh run, use a separate copy with the original analysis retained elsewhere, then run`python scripts/run_study.py`, `python scripts/check_outputs.py`, `python scripts/analyze.py`, `python scripts/project_site.py`and`python scripts/check_projection.py`. A fresh training run may differ numerically across platforms; the published outputs are the preserved first collection. Frozen settings and explicit differences from the author pipeline are in PROTOCOL.md.

## Scope and attribution

Paper: Tolooshams and colleagues, Neuron2025, DOI10.1016/j.neuron.2025.02.006. The paper itself proposes missing-sample handling. This is an established masked-likelihood adaptation, not a claimed novel algorithm or complete paper reproduction. Event support is given. The biological release has39files/8,638trials rather than the paper's40neurons/8,786trials. Artificial gaps are not natural dropout annotations. Descriptive intervals do not establish independent animals or a population effect. Component curves decompose saved logits; they do not certify recovered mechanisms.

Our code is MIT. Released/derived scientific data are CC BY4.0 with source attribution. Author-code adaptations retain the upstream MIT notice; see THIRD_PARTY_NOTICES.md. Private intake, contact decisions, outreach and source PDFs are not part of this repository.
