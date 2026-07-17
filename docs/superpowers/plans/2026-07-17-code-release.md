# HeadRouter Code Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish a curated HeadRouter implementation and a VidCom2-style repository presentation that records the 2026-07-10 ACM MM 2026 acceptance.

**Architecture:** Keep the routing equations in a small CPU-testable module, expose a configuration helper, and preserve the verified Qwen2.5-Omni experiment integration as a model snapshot. Package the three calibrated profiles as data files and provide one configurable inference example; keep raw cluster artifacts out of Git.

**Tech Stack:** Python 3.10, PyTorch, Transformers/Qwen2.5-Omni, pytest, Markdown, static HTML, GitHub Pages.

---

### Task 1: Routing mathematics

**Files:**
- Create: `headrouter/routing.py`
- Create: `headrouter/__init__.py`
- Test: `tests/test_routing.py`

- [ ] **Step 1: Write failing CPU tests**

Cover profile validation, entropy-normalized selectivity, Gaussian coefficients summing to one, weighted token importance, and temporally ordered top-k selection. Use deterministic tensors and assert exact shapes plus numerical tolerances with `torch.testing.assert_close`.

- [ ] **Step 2: Run tests and confirm the module is missing**

Run: `python3 -m pytest tests/test_routing.py -q`
Expected: collection fails with `ModuleNotFoundError: No module named 'headrouter'`.

- [ ] **Step 3: Implement the minimal public API**

Implement an immutable `RoutingResult` with `weights`, `coefficients`, `selectivity`, and `spread` fields. Expose `compute_selectivity(per_head_attention)`, `gaussian_route(per_head_attention, profiles, centers, sigma)`, `weighted_token_importance(per_head_attention, head_weights)`, and `select_tokens(importance, pruning_ratio, min_tokens_to_keep=1)` with PyTorch tensor annotations.

Validate dimensions, finite values, matching profile names/head counts, `sigma > 0`, and `0 <= pruning_ratio < 1`. Normalize attention rows and profile weights before use.

- [ ] **Step 4: Run the routing tests**

Run: `python3 -m pytest tests/test_routing.py -q`
Expected: all routing tests pass on CPU.

- [ ] **Step 5: Commit**

Run: `git add headrouter tests/test_routing.py && git commit -m 'Add tested HeadRouter routing core'`.

### Task 2: Profiles and configuration helper

**Files:**
- Create: `headrouter/config.py`
- Create: `configs/qwen2_5_omni_3b/layer1/semantic.json`
- Create: `configs/qwen2_5_omni_3b/layer1/uniform.json`
- Create: `configs/qwen2_5_omni_3b/layer1/acoustic.json`
- Create: `configs/qwen2_5_omni_3b/routing.json`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing profile/config tests**

Use a nested fake model config and verify that `load_profiles()` returns three normalized 16-head tensors and `configure_headrouter()` sets pruning layer 2, pruning ratio, no-RoPE paper mode, dynamic routing, profile directory, centers, and bandwidth.

- [ ] **Step 2: Run the tests and confirm failure**

Run: `python3 -m pytest tests/test_config.py -q`
Expected: import failure for `headrouter.config`.

- [ ] **Step 3: Add cleaned profile JSON and helper functions**

Implement `load_profiles(profile_dir)`, `load_routing_config(path)`, and `configure_headrouter(model, pruning_ratio=0.6, pruning_layer=2, profile_dir=None, routing_config=None)` with `Path`, dictionary, tuple, and PyTorch tensor annotations.

The helper must reject unsupported ratios/layers and must not contain absolute machine paths. Preserve internal `hawk_*` flags only as implementation compatibility details.

- [ ] **Step 4: Run all CPU tests**

Run: `python3 -m pytest tests/test_routing.py tests/test_config.py -q`
Expected: all tests pass.

- [ ] **Step 5: Commit**

Run: `git add headrouter configs tests/test_config.py && git commit -m 'Add HeadRouter profiles and model configuration'`.

### Task 3: Qwen2.5-Omni integration snapshot

**Files:**
- Create: `headrouter/models/__init__.py`
- Create: `headrouter/models/modeling_qwen2_5_omni.py`
- Modify: `headrouter/config.py`
- Test: `tests/test_source_integrity.py`

- [ ] **Step 1: Write source-integrity tests**

Parse the model file with `ast`, assert that it imports Qwen configuration from `transformers.models.qwen2_5_omni`, and reject `/mnt/`, `/data/`, `/home/`, or the old `hepeize-20251016` path.

- [ ] **Step 2: Verify the test fails because the snapshot is absent**

Run: `python3 -m pytest tests/test_source_integrity.py -q`
Expected: failure stating that `headrouter/models/modeling_qwen2_5_omni.py` does not exist.

- [ ] **Step 3: Import and sanitize the experiment implementation**

Mechanically copy `/Users/hepeize/Work/Code/modeling_qwen2_5_omni_fastv.py`, change local configuration imports to the official Transformers package path, remove automatic cluster-directory discovery, and label the internal HAWK name as the pre-release codename.

- [ ] **Step 4: Connect dynamic routing**

When the no-RoPE QK probe produces `[heads, audio_tokens]`, call `gaussian_route`, recompute token importance with the routed weights, and save routing coefficients/spread in the existing debug dictionary. Keep static-profile behavior as a fallback when dynamic routing is disabled.

- [ ] **Step 5: Run integrity and syntax checks**

Run: `python3 -m pytest tests/test_source_integrity.py -q && python3 -m compileall -q headrouter`
Expected: tests pass and compileall exits 0.

- [ ] **Step 6: Commit**

Run: `git add headrouter/models headrouter/config.py tests/test_source_integrity.py && git commit -m 'Add Qwen2.5-Omni HeadRouter integration'`.

### Task 4: Reproducible example and packaging

**Files:**
- Create: `examples/qwen2_5_omni_inference.py`
- Create: `requirements.txt`
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `LICENSE`
- Test: `tests/test_example_cli.py`

- [ ] **Step 1: Write a CLI parser test**

Import the example without loading a model and assert that `build_parser()` accepts explicit `--model`, `--audio`, `--prompt`, `--pruning-ratio`, `--profile-dir`, and `--output` values.

- [ ] **Step 2: Run the test and confirm the example is absent**

Run: `python3 -m pytest tests/test_example_cli.py -q`
Expected: import failure for the example module.

- [ ] **Step 3: Implement the example**

Delay heavyweight imports until `main()`, require all local paths through CLI arguments, load `Qwen2_5OmniProcessor`, load the bundled model snapshot, apply `configure_headrouter`, run deterministic text generation, and write a small UTF-8 JSON result. Never default to a cluster path.

- [ ] **Step 4: Add package metadata and ignore rules**

Declare Python 3.10+, the `headrouter` package, JSON package data, Apache-2.0 licensing, and runtime dependencies. Ignore checkpoints, datasets, results, logs, caches, build products, editor state, and credential files.

- [ ] **Step 5: Run tests and source compilation**

Run: `python3 -m pytest -q && python3 -m compileall -q headrouter examples`
Expected: all tests pass and compileall exits 0.

- [ ] **Step 6: Commit**

Run: `git add examples requirements.txt pyproject.toml .gitignore LICENSE tests/test_example_cli.py && git commit -m 'Add reproducible HeadRouter inference example'`.

### Task 5: VidCom2-style repository and project page

**Files:**
- Create: `README.md`
- Modify: `docs/index.html`
- Modify: `docs/README.md`

- [ ] **Step 1: Rewrite the repository README**

Use the section order: centered title/authors/affiliations/tagline/badges; News; Highlights; Overview; Core Code; Installation; Quick Start; Evaluation; Citation; Acknowledgment; Contact. Add `2026.07.10` acceptance news and link arXiv `2604.23717`, ACM MM 2026, the project page, core code, and issues.

- [ ] **Step 2: Update the project page**

Add an ACM MM 2026 acceptance pill/news block, expose the code and installation links, and keep existing assets/responsive layout. Use the same title, author order, arXiv ID, acceptance date, and citation as the README.

- [ ] **Step 3: Validate local links and dates**

Run a script that extracts local Markdown/HTML targets, verifies each file exists, and asserts both `README.md` and `docs/index.html` contain `2026.07.10`, `ACM MM 2026`, and `2604.23717`.

- [ ] **Step 4: Commit**

Run: `git add README.md docs/index.html docs/README.md && git commit -m 'Refresh HeadRouter repository presentation'`.

### Task 6: Release audit and GitHub publication

**Files:**
- Inspect: all files changed from `origin/main`

- [ ] **Step 1: Run final validation**

Run routing/config/source/example tests, `compileall`, `git diff --check`, local-link validation, and JSON parsing for every committed profile.

- [ ] **Step 2: Run release-scope scans**

Reject credential signatures, absolute cluster paths, Slurm artifacts, `.pyc`, raw output/results directories, and files larger than GitHub's normal source-code expectations. Inspect `git status -sb` and `git diff --stat origin/main...HEAD`.

- [ ] **Step 3: Commit any audit-only fixes**

Stage only explicit release paths and commit with `Polish HeadRouter code release` if validation required changes. Do not stage unrelated files.

- [ ] **Step 4: Push and open a draft PR**

Run: `git push -u origin codex/release-code-and-refresh-readme`, then create a draft pull request targeting `main` with scope, motivation, validation, and the explicit limitation that full GPU benchmark execution was not performed locally.

- [ ] **Step 5: Report publication state**

Return branch, commits, PR URL, validation results, repository visibility, and any remaining user action (normally review/merge the draft PR).
