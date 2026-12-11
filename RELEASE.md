# Publication handoff

The experiment program is complete. This tree is the consolidated publication repository; the manuscript is a separate Overleaf project. No scientific settings, pinned manifests, or run-contract adapters have changed since the successful fresh run. Historical identifiers inside immutable kernels and manifests are necessary for provenance, not public experiment names.

## What has been validated

- The author executed the complete 14-stage fresh workflow on the original GPU server, with the original CUDA environment and checkpoint bytes, in a separate workspace. Server-side receipt verification reported 14/14.
- `validation/fresh_reproduction/` contains the actual exported report, group tables, headline CSV, server aggregate comparison, selected arithmetic replay and its inventory. The raw fresh files and scheduler state are not included in this export.
- `python verification/check_release.py` compares these outputs to the original reference summaries. Every group table and principal result agrees. The two last-digit differences in local pilot reaggregation and the one-unit zero-tolerance witness difference for context 006 are explicitly recorded in `validation/release_check.json`. All direct primary-tolerance margins, 28 binary decisions and 14 upper checks agree. The check is not a new independent raw replay.
- `python verification/check_analytic_example.py` verifies the exact rational 16-orbit example in the appendix. The 20 existing CPU regression tests also pass. `bw verify --samples PATH` has verified all 37 distinct members of the two original selected raw archives.
- Clean-machine GPU installation, network downloads, full external replication and full fresh raw transfer remain unverified. The public API covers scalar/vector representation-only widths; the higher-dimensional experimental kernels are accessible through the reproduction workflow.

## Evidence deposition

Archive the repository and the separately supplied original selected-case raw archives. Use a repository or data archive with an immutable release identifier (for example, Zenodo or an institutional repository). The selected archive contains six principal positive contexts plus one deliberately selected control, not a random sample. The selected raw archive filenames retain their historical identifiers for compatibility with the checker. Verify them before extraction; see REPRODUCTION.md. Model/SAE checkpoint weights are not redistributed in the code package.

The full original raw archives remain on the GPU server, with the 12 SHA-256 receipts and inventory under `data/provenance/`. Deposit these only after checking redistribution rights and privacy, including derived SAE parameters, activations and logits. The complete original and fresh run trees are not interchangeable. Preserve the fresh scheduler state (`runs/paper/.behavioral-widths-fresh.json`), stage logs, raw outputs and exported reports as separate fresh-run evidence; the state binds paths, runtime, and output hashes. Review paths and metadata before public dissemination; do not redact or change frozen bytes in place. If needed publish a separately labelled redacted metadata copy alongside the original hash. Keep an additional backup of all raw archives and the pilot witnesses. No public DOI or remote repository has been invented.

## Author decisions before public release

- Confirm rights in code and derived data, choose an appropriate code license and data license, add the corresponding actual license texts and attribution notices. Model/SAE terms are separate. Do not assume a license on generated/derived artifacts from the software license.
- Confirm author names, affiliations, funding/conflict disclosures, citation metadata and the substantive AI disclosure. The anonymous manuscript must not identify the author during double-blind review. Review the original environment metadata and frozen prompts before making source/evidence public.
- Compile the independent manuscript with the official ICML 2027 kit and address the actual submission page limit before submitting; the present full-length research draft intentionally retains the content. Use anonymous evidence access during review if required. Add actual archive URLs/DOIs after deposition, not before.
- Keep the single repository; there is no need to rerun exploratory experiments or revise validated numerical settings. Required design-selection stages remain as lineage dependencies, not headline claims.
