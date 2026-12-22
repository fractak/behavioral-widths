# Reproduction contract

## What is frozen

The two original cohort manifests, all 48 required numerical source modules (including 36/43 manifest entries), and all original reference summaries retain their original bytes. The original source-only archive contains 176 Python files; unrelated exploratory runners are not exposed. Original prompt selection and historical exclusion records are retained as provenance, rather than regenerated from exploratory cohorts. Seed 67, prompt/token selection, budgets, ranks, gains, tolerance grids and all measurement procedures remain unchanged. The original model identity records include file-level SHA-256 hashes. The Qwen commits are byte-matched reproduction sources, not proven historical download commits. Each original model/SAE file must match its pinned digest before inference.

## Paper runtime

The original experiment runtime is Python 3.10.12, torch 2.7.1+cu128, NumPy 2.2.6, SciPy 1.15.3 and transformers 5.13.1. All installed versions are recorded in `data/provenance/original_environment.json`; `requirements-paper.txt` extracts the direct runtime dependencies. The CPU CLI can be installed separately and launch a CUDA environment via `--python`. The completed same-server reproduction used the original author's CUDA interpreter, without modifying that environment or its source tree. On a new Linux/CUDA machine, a candidate installation is:

```bash
python3.10 -m venv ~/bw-paper-env
source ~/bw-paper-env/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-paper.txt
```

This is a documented environment recipe, **not a tested platform-independent lockfile**. Verify the driver, CUDA availability, wheel availability and all pinned runtime versions. The scheduler's preflight enforces the four original library versions and records Python and GPU metadata. The original runtime's optional acceleration libraries must not be silently introduced or removed when comparing numerical outcomes. Model download requires network access and approval of the gated Llama terms; the inference stages use local/offline mode. The separate same-server run validated the fresh GPU workflow using existing verified checkpoints; network download and a clean-machine GPU environment installation remain untested.

## Published stages

`bw reproduce` runs these named stages in dependency order. Each output directory is separate from the original experiment tree. Internal kernel filenames and raw-run directory identifiers remain historical to preserve unmodified code and archive compatibility; users need not call them directly.

| Stage | Paper purpose | Dependency |
|---|---|---|
| nested | Nested dimensionality certificates | Frozen cohort and checkpoints |
| arithmetic | Integer witness audit | Nested raw records |
| physical | Exhaustive physical/SAE/logit replay | Nested, arithmetic |
| metric | Distance/packing/spectral comparators | Physical cache |
| direction | Matched direction controls | Nested, physical |
| dose | Dose and boundary controls | Direction, physical |
| boundary | Boundary-adapted geometry | Dose and direction |
| prospective | Frozen prospective intervention study | Frozen prospective cohort, boundary receipt |
| gram | Paired Gram comparator | Prospective raw measurements |
| representation-fiber | Cached fiber representation evaluation | Prospective |
| representation-neutral | Donor-random representation evaluation | Fiber stage, prospective, checkpoints |
| behavior-cached | Cached behavioral evaluation | Representation, prospective |
| behavior-matched | Fresh matched behavioral evaluation | Cached behavior, checkpoints |
| optimization | Fixed-subset vector-width pilot | Complete representation and behavior |

The independent checker and reporting run after the measurement stages. The two split-stage predecessor trees are copied into the corresponding final output trees before the next phase; this preserves predecessor receipt bytes during interruption/resume. No full raw predecessor tree is copied to the author's old repository.

## Portable lineage, not weakened checks

`bw reproduce` creates a fresh workspace with a run contract binding source/config fingerprints, model directory, interpreter and adapter source. It derives the nested manifest by replacing only model/SAE paths and recomputing its canonical digest. After the boundary stage is complete, the prospective manifest is derived with the same path changes and the actual new nested-manifest and boundary-summary identities. The frozen scientific fields and historical selection metadata remain unchanged. The original manifests are not edited.

Each stage is run in a new interpreter with original source modules. The isolated adapter rebinds only explicitly enumerated historical manifest/summary constants, from validated earlier-stage receipts. Original values are checked before rebinding, original module bytes are verified, the actual new input links are retained in output settings, and kernel assertions remain enabled. All other static settings are checked against the recorded protocol; file and cohort coverage, completion flags and physical replay conditions are checked before the scheduler accepts a stage. The stage receipt includes every output file's size and SHA-256, the summary digest and all predecessor receipt digests. Before continuing or reporting, check the receipts. `bw verify --workspace` rehashes the full completed outputs. Reporting commands verify summary and contract links; use the full verify command first to check raw files as well. Checkpoint byte checks are repeated on a new invocation. The scheduler does not sign receipts, and this design is an integrity check, not an adversarial secure execution sandbox.

An interrupted stage stays unfinished; original kernel resume rules apply. `bw reproduce --through nested` stops only after that complete stage, not after a different reduced cohort. Resume with identical arguments and no `--through`, or extend the named stopping point. Do not edit a run's manifests, source files, or results in place. For a different code/runtime configuration, use a new workspace. A completed fresh run may differ scientifically from the reference; `bw report --workspace` writes those observed group/headline differences to `comparison.json` rather than substituting historical values. Reporting expects valid aggregate schemas; unusual all-ineligible cases may still require reporting adjustments. No tolerance for accepting changed scientific outcomes has been declared. The current independent checker uses the fixed seven originally selected contexts; a missing or changed case may prevent replay and must be investigated, not omitted.

## Recorded evidence replay

`bw verify` validates original recorded files and aggregates. `bw verify --samples` checks 37 unique raw sample files against the historical inventory. `bw independent --raw-root PATH` reconstructs and verifies the selected seven recorded contexts; `bw independent --workspace PATH` uses the fresh prospective receipt as its own input inventory. The checker validates integer quadratic inequalities and constructive upper witnesses conditional on recorded measurements/active supports and standard numerical assumptions. It does not certify every inactive SAE score or independently evaluate model logits. The historical receipts cover 12 archives, 2,049 members and about 22.71 GB; the complete archives are not included. The full SOCP pilot witness files are separately server-side.

The earlier strict bridge is retained for the existing-node raw replay use case, rather than silently modifying frozen historical manifests:

```bash
# Run with the original pinned environment and paths; copy to a separate empty directory.
bw prepare --workspace /path/to/copied-evidence --raw-root /path/to/original-tree
bw replay prospective --workspace /path/to/copied-evidence
bw replay representation --workspace /path/to/copied-evidence
bw replay behavior-cached --workspace /path/to/copied-evidence
bw replay behavior-matched --workspace /path/to/copied-evidence
bw report --workspace /path/to/copied-evidence --output results/replay
```

These same-code replays can rewrite derived summaries in the copied workspace and require the original paths and exact dependency hashes. They are not a fresh portable run. Do not use them on a fresh scheduler workspace, which would invalidate its receipts. The separate-code checker is the read-only verification path for fresh outputs.

## Validation and remaining acceptance work

- Original source audit, reference reaggregation, core mathematical tests, portable handoff schemas, receipt tamper rejection and simulated interruption/resume passed locally. The handoff fixture uses transformed historical summaries and placeholder dependency files; it is not an experiment run.
- All 14 selected raw panels were independently recalculated from the uploaded original measurements. All 28 original binary exclusion outcomes match and all 14 constructive checks pass. This is conditional arithmetic replay, not full-model replication.
- All 14 stages of the fresh CUDA chain completed on the original GPU node in a separate workspace; the author reported that the complete stage receipt verification passed. The fresh export contains the workspace report, group tables, exact aggregate comparison and independent selected-case replay. All group tables and principal outcomes agree with the reference; a local reaggregation of the ancillary optimization pilot can differ in final floating-point digits. A separate clean-node execution and transfer of the complete fresh raw workspace are still outstanding.
- Reusable higher-dimensional API extraction is not complete; the relevant kernels remain available through the reproduction workflow. The principal group tables and selected audit outcomes have been reconciled; all raw fresh measurements have not been transferred. The package intentionally retains the actual reported numerical kernels rather than inventing a new implementation or relabeling fixture execution as inference.
- Establish public content-addressed archive locations, code license, model redistribution terms, metadata/privacy review and author-approved publication details. See RELEASE.md for the remaining author-controlled publication decisions.

## Same-mesh comparator and gain sensitivity

After completing the prospective intervention stage, run:

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=2

    python verification/audit_simplex_comparators.py --self-test

    python verification/audit_simplex_comparators.py --root runs/paper/runs/v70_prospective_67 --output results/paper/simplex_comparison.json

The full audit covers 128 planned arm slots and 118 completed panels.
It requires the completed prospective raw workspace.

Recorded results are available in:

    validation/comparators/simplex_comparison.json

Gain intervals are conservative inner intervals derived from saved
witnesses. The audit is retrospective and conditional on recorded
measurements, numerical envelopes and arithmetic assumptions.
