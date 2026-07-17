# HeadRouter code-release design

## Goal

Turn the private paper repository into a curated, reproducible research-code release and refresh its repository presentation following the information hierarchy used by VidCom2. Record that HeadRouter was accepted by ACM MM 2026 on 2026-07-10.

## Options considered

1. **Raw experiment dump.** Copy all of `HAWK_exp`. This is fast but would publish roughly 1 GB of Slurm logs, caches, per-sample paths, internal drafts, and results that are neither portable nor useful to users.
2. **Curated research release (selected).** Publish the paper implementation, routing profiles, one clean evaluation path, tests, and documentation. This preserves the scientific implementation while removing machine-specific and private artifacts.
3. **Full framework rewrite.** Reimplement the method as a general multi-model library. This would be cleaner eventually, but it introduces unnecessary risk before the first release and cannot be validated across all supported GPU models in the current environment.

## Repository structure

- `README.md`: VidCom2-inspired project header, authors, badges, News, Highlights, Overview, core-code map, setup, quick start, evaluation, citation, acknowledgments, and contact.
- `headrouter/`: reusable routing math and a Qwen2.5-Omni integration snapshot derived from the experiment code.
- `configs/qwen2_5_omni_3b/`: semantic, uniform, and acoustic layer-1 head-weight profiles plus routing centers and bandwidth.
- `examples/`: a small, configurable inference/evaluation entry point with no cluster-specific paths.
- `tests/`: CPU-only unit tests for selectivity, Gaussian mixing, weighted importance, profile validation, and top-k selection.
- `docs/`: existing paper project page, updated with the ACM MM 2026 acceptance and code links.
- Root packaging files: dependency constraints, license, and ignore rules.

## Public API and data flow

1. The Qwen2.5-Omni integration obtains position-agnostic text-to-audio attention distributions from layer `M-1`.
2. `headrouter.routing` computes entropy-normalized per-head selectivity and its standard deviation.
3. Gaussian routing mixes semantic, uniform, and acoustic profiles using calibrated centers and bandwidth.
4. The mixed head weights produce per-token importance; top-k selection retains the requested token budget while preserving temporal order.
5. A configuration helper applies the method settings to the model without requiring users to know the experimental `hawk_*` configuration names.

## Release scope

Include source code, small JSON profiles, documentation assets, and CPU tests. Exclude checkpoints, datasets, raw predictions, Slurm logs, `.out`/`.err` files, cache files, generated plots not used by the page, absolute cluster paths, and internal research notes.

The experimental implementation used the internal codename `HAWK`. Public documentation and APIs use `HeadRouter`; backward-compatible internal configuration names may remain inside the model snapshot where renaming would risk changing behavior.

## Validation

- Parse and compile all Python files.
- Run CPU-only unit tests for routing math and profile loading.
- Scan the intended commit for credential patterns and machine-specific absolute paths.
- Verify all README and project-page local links resolve.
- Inspect the final staged diff and stage only files in this release.

GPU inference is not claimed as executed locally because the current machine lacks the required `transformers`/CUDA runtime and Qwen2.5-Omni checkpoint. The README will distinguish source validation from full benchmark reproduction.

## Publication workflow

Work on `codex/release-code-and-refresh-readme`, commit only the curated release, push the branch, and open a draft pull request against `main`. Repository visibility is unchanged.
