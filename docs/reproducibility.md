# Reproducibility status

This document distinguishes what the repository currently verifies from what
is still required for a complete paper artifact. It is deliberately explicit:
passing model unit tests is not equivalent to reproducing an experimental
table.

## Current artifact inventory

| Component | Status | Evidence or next action |
| --- | --- | --- |
| APR kernel implementation | Available | `src/apr_har/layers.py` |
| Reference APR classifier | Available | `src/apr_har/models.py` |
| Forward/backward tests | Available | `tests/` |
| Strided APR activation test | Available | `test_every_apr_net_stage_uses_the_adaptive_operator` |
| Branch-composition test | Available | `test_apr_block_adds_adaptive_and_local_branches` |
| Installable environment | Partial | Python/PyTorch bounds are declared; a frozen publication lockfile is pending |
| Dataset acquisition | Missing | Add source URLs, versions, checksums, and license notes |
| Preprocessing pipeline | Missing | Add windowing, resampling, normalization, and label mapping code |
| Subject splits | Missing | Commit exact train/validation/test subject identifiers |
| Training entry point | Missing | Add a configuration-driven train/evaluate CLI |
| Paper configurations | Missing | Add one immutable configuration per reported experiment |
| Checkpoints | Missing | Publish with checksums and model/config metadata |
| Result tables | Missing | Generate from machine-readable run outputs, not hand-edited Markdown |

## Minimum experiment contract

Every experiment should be recoverable from one command and one versioned
configuration. A recommended interface is:

```text
python -m apr_har.train --config configs/<dataset>/<experiment>.yaml --seed 1
python -m apr_har.evaluate --run outputs/<run-id> --split test
```

The training command should save:

1. the fully resolved configuration;
2. the git commit and dirty-worktree state;
3. Python, PyTorch, CUDA, cuDNN, and device versions;
4. the random seed and deterministic-algorithm settings;
5. per-epoch metrics and the selected checkpoint;
6. predictions, labels, and subject identifiers for test examples.

## Dataset protocol checklist

For every benchmark, document:

- canonical dataset name, source URL, version, and checksum;
- sensor channels, units, sampling rate, and missing-value policy;
- window length and stride in samples and seconds;
- normalization statistics and whether they are fit on training data only;
- subject-independent split identifiers;
- class mapping and any discarded or merged labels;
- imbalance handling and the exact metric implementation.

Never infer a missing protocol from a similarly named paper or repository. The
split and preprocessing details must match the experiment that produced the
reported number.

## Statistical reporting

Use several predeclared random seeds and report each individual result together
with mean and standard deviation. Include both accuracy and macro-F1 for
multi-class HAR unless the paper motivates another primary metric. Hyperparameter
selection must use only training and validation data; evaluate the held-out test
split after the selection rule is fixed.

For comparison tables, record the provenance of every baseline number. Prefer
re-running baselines under the same split and preprocessing pipeline. Mark
numbers copied from prior publications instead of presenting them as directly
comparable measurements.

## Efficiency reporting

Parameter count and FLOPs/MACs are useful but insufficient. Also report latency
and peak memory on named hardware, including batch size, input shape, warm-up,
number of timed repetitions, precision, and software versions. APR reconstructs
dense kernels dynamically, so theoretical parameter savings and measured
runtime should be reported separately.
