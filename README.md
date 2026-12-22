# Behavioral Widths

Finite, stability-constrained behavioral sufficiency certificates for neural representations. Companion software for *Beyond Reconstruction: Certifying Behavioral Sufficiency in Neural Representations*.

One repository, with a fixed publication experiment workflow. The manuscript is maintained separately in Overleaf; figure-generation code lives here. The original development cohorts are not rerun. The internal `_frozen/` directory preserves the byte-identical numerical kernels and required helpers; their historical names are provenance, not public experiment names.

**Validated reproduction.** The complete 14-stage workflow ran on the original GPU server in a separate workspace, using the original checkpoint files and numerical environment. All stage receipts passed server-side verification. The exported group tables and headline comparison agree with the reference, including the six positive contexts; all 28 selected exclusion decisions and 14 upper witnesses agree under separate-code arithmetic replay. The exported reports are bundled in `validation/fresh_reproduction/`. This is same-server software reproduction, not independent external replication, verification of every raw activation, or a clean-machine GPU installation test.

## Installation and recorded results

Run from the repository root, using Python 3.10+ and a modern build backend (setuptools >=64). Create a dedicated CPU environment if needed.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[figures,hub]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
bw verify
python -m unittest discover -s tests -v
bw demo
bw report --output results/reference
bw figures --output results/reference/figures
```

These commands use the **bundled recorded summaries**, not fresh inference. They regenerate `report.json`, `headline.csv`, `tables.json`, and three figures (`methodology_pipeline`, `dimensionality_certificates`, `representation_benchmark`) as PDF, PNG and SVG. The artwork is reconstructed from the numerical sources and earlier design, not claimed pixel-identical to the original Overleaf figures. No LaTeX installation is required.

Reference checks: 48 immutable source modules, 36/43 manifest source entries, 17 reference/provenance files, nested increase 38/64, prospective exact five at 0.001 in 6/64 (all Llama IOI), topology-only 66/118 at zero tolerance, guided correct-probability SAE-only insufficiency 60/60 matched pairs, median lower bound 0.0242 percentage points, and 4.1347% optimization interval reduction. All incomplete and negative contexts remain in the denominator.

## Full paper reproduction

Use the pinned CUDA runtime described in [REPRODUCTION.md](REPRODUCTION.md). The CPU CLI may launch a separate pinned GPU interpreter; no original experiment working directory is needed. The four checkpoint repositories and all 25 required file hashes are pinned in `configs/checkpoints.json`.

```bash
# Optional: fetch exact pinned model/SAE files (large gated downloads).
bw download --models models
# Check local checkpoint bytes and exact GPU runtime without inference.
bw preflight --models models --python /path/to/paper-env/bin/python
# Run all reported experiments, with checkpoints and logs in one workspace.
bw reproduce --models models --python /path/to/paper-env/bin/python --workspace runs/paper
# Validate completed stage receipts; run the independent selected-case replay.
bw verify --workspace runs/paper
bw independent --workspace runs/paper --output results/paper/independent_certificates.json
# Use the newly measured outputs, not bundled reference summaries.
bw report --workspace runs/paper --output results/paper
bw figures --workspace runs/paper --output results/paper/figures
```

For a staged first run, append `--through nested` to `bw reproduce` to complete only the first paper stage. Then remove `--through nested` and use the same model directory, interpreter and workspace to continue. `bw status --workspace runs/paper` shows completed and unfinished stages. A failed stage is not marked complete; its original kernel resume checks stay active. Keep the workspace and logs intact. A new configuration or code change needs a new workspace. Checkpoint verification and receipt verification perform substantial disk reads. The complete recorded run occupies about 23 GB before model weights, staging copies and other overhead; allow additional free space.

The portable adapter preserves scientific parameters, cohort selection, code fingerprints and original runtime constraints. It derives new manifest identities for relocated checkpoint paths and binds the later input pins to verified, newly completed outputs. The original manifests are unchanged. It does **not** substitute old summaries for fresh measurements or turn off assertions. See the reproduction contract for limitations and exact validation levels. `comparison.json` reports observed aggregate differences relative to the reference; a difference is not silently suppressed. Hardware differences may change numerical outcomes or cause strict numerical replay checks to reject a run.

## Recorded raw evidence

The raw archives are not bundled. The original server inventory and archive receipts are included. With the original raw run tree available, verify it without modifying it:

```bash
bw verify --raw-root /path/to/original-run-tree
bw independent --raw-root /path/to/original-run-tree --output results/reference/independent_certificates.json
```

The independent checker can also run against the two selected-context archives (`mnsd_v70_verification_sample.tar.gz`, `mnsd_v70_remaining_positive.tar.gz`). First run `bw verify --samples /path/to/archives`; extract only verified archives into a new empty scratch directory. Pass that scratch root to `bw independent --raw-root`. The checker is conditional on recorded active SAE support and logits, not an independent replay of neural inference. All seven contexts and fourteen panels were freshly verified in this build; the six positive recentered cases survived, and the control remained inconclusive.

The optional `bw prepare`, `bw run` and `bw replay` commands preserve the strict historical replay bridge. They operate on a separate copied workspace and expect original pinned paths/summary identities. They are not needed for the portable fresh workflow. See REPRODUCTION.md.

## Reusable API

```python
from behavioral_widths import scalar_width, vector_width, verify_vector_witness

print(scalar_width([[0], [1], [2]], [0, 2, 4], K=1))
S = [[0], [0], [0]]
Y = [[0, 0], [1, 0], [0.5, 0.8660254037844386]]
result = vector_width(S, Y, K=0)
verify_vector_witness(S, Y, 0, result)
print(result['lower'], result['upper'])
```

The scalar result is exact apart from conservative rational distance enclosures. The vector optimizer proposes numerical candidates and certifies repaired primal and flow lower bounds using rational arithmetic; it does not promise exact numerical optima. An optional direct conic backend is available with `.[conic]` (not tested here). The higher-dimensional experiment implementations are still internal frozen kernels, not a refactored general-purpose public API.

## Layout

- `src/behavioral_widths/`: public API, CLI, portable scheduler, scientific reporting and frozen numerical kernels.
- `configs/`: immutable cohort manifests and checkpoint fingerprints.
- `data/reference/`, `data/provenance/`: recorded summaries, environment and archive identities.
- `verification/`: separate mathematical witness checker and historical regression tests.
- `figures/`: stand-alone figure code for Overleaf.
- `tests/`, `validation/`: regression tests and executed validation records.

## Validation and archival evidence

```bash
python verification/check_release.py
python verification/check_analytic_example.py
sha256sum -c SHA256SUMS
```

The first check reconciles the bundled fresh report and group tables with the immutable reference summaries, verifies the fixed selected-context audit outcomes, and reports any explicitly bounded last-digit pilot difference. It does not rehash the full fresh raw workspace. The second checks all 16 antipodal facet orbits of the rational positive-leakage example. See [RELEASE.md](RELEASE.md) for the evidence manifest, validation boundaries, and archival instructions. Original raw sample archives are distributed separately from code; the full raw archives and model weights are not bundled. No manuscript is included. No code/data license or public archive URL has been assigned without author approval.

## Same-mesh comparator audit

The retrospective comparator audit evaluates the weighted simplicial
certificate against a diameter-based obstruction on all 118 completed
prospective intervention panels.

| Tolerance | Weighted only | Diameter only | Both | Neither |
|---|---:|---:|---:|---:|
| 0 | 66 | 0 | 0 | 52 |
| 0.0001 | 56 | 0 | 0 | 62 |
| 0.001 | 6 | 0 | 0 | 112 |

Every weighted exclusion has a matching five-coordinate upper certificate.
All six primary positive cases retain exact minimum dimension five
throughout the common certified interval 1.0038 <= L/L0 <= 2.0057
at fixed K = 500 L0.

The comparison uses recorded measurements and requires no additional
model inference. Neither certificate universally dominates the other.

- Audit implementation: `verification/audit_simplex_comparators.py`
- Recorded results: `validation/comparators/simplex_comparison.json`
