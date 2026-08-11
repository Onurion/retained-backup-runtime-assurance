# Experiment tiers

Every experiment introduced by the `Analysis.pdf` revision writes here. The
original campaign directories under `results/ma_isrl/` are left untouched.

```text
experiments/
  protected/     frozen: registry of immutable artifacts, never written by a runner
  development/   exploratory work; tuning is allowed here and only here
  replication/   frozen public replication campaign; no tuning after freeze
  ablations/     matched mechanism ablations (incremental vs synchronous, ...)
  sensitivity/   delay, mismatch, tolerance and route-contract sensitivity
  scaling/       team-size computational envelope
```

## Rules enforced in code

`src/ma_isrl/provenance.py` is the single enforcement point.

1. **Protected artifacts are immutable.** `assert_writable()` raises
   `ProtectedArtifactError` before any write that would touch a path matched by
   `PROTECTED_PATTERNS`. There is no override argument. The frozen V1/V2/V3
   campaigns are never resumed, rerun, repaired or extended.
2. **Seed domains are disjoint.** `SEED_DOMAINS` gives each tier its own
   scenario and noise seed band, and `assert_seed_in_tier()` refuses a seed from
   another tier. The protected band 60000–64999 is refused for every
   non-protected tier.
3. **Datasets carry provenance.** `provenance_stamp()` records tier, campaign,
   seed domain, configuration hash, implementation hash, git commit and the
   interpreter/library environment. Analysis scripts read it back with
   `dataset_tier()`.
4. **Tables cannot mix tiers.** `assert_no_tier_mixing()` raises
   `ProvenanceMixingError` if one manuscript table is built from datasets of
   more than one tier.

## Seed domains

| Tier | Scenario seeds | Noise seeds |
| ---- | -------------- | ----------- |
| protected (frozen, inherited) | 60000–62499 | 62500–64999 |
| holdout (RQ3 incremental vs synchronous) | 70000–70499 | 70500–70999 |
| development | 72000–72499 | 72500–72999 |
| sensitivity | 75000–75499 | 75500–75999 |
| scaling | 76000–76499 | 76500–76999 |
| ablations | 77000–77499 | 77500–77999 |
| replacement_ablation | 85000–85499 | 85500–85999 |
| smoke | 79000–79049 | 79050–79099 |
| replication | 80000–82499 | 82500–84999 |

Historical development seeds 50000–59999 are retired and are not reissued.

## Verifying the protected campaign

```bash
python protect_artifacts.py --verify
```

This recomputes the SHA-256 of every file in `experiments/protected/REGISTRY.json`
and fails if any protected artifact is missing or modified.
