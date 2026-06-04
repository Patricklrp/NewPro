# Two-Week Research Progress Side-Agent Report - 2026-06-01

Scope: side-agent summary only. No code changes, no experiment interruption, and no existing experiment logs were modified. Main sources: `docs/experiment_iteration_log.md`, `docs/current_progress_summary_20260525.md`, `docs/weekly_research_progress_20260526.md`, `docs/sidecar_two_week_summary_20260601.md`, and recent `logs/auto_iter/*/summary.json` / partial analysis files.

## 1. Overall judgment

The project has moved from benchmark-specific penalty tuning to a much clearer unified hypothesis:

**CHAIR and POPE are both object-commitment risk-control problems.** CHAIR is a multi-step sequence of generated object commitments in a long caption; POPE is the horizon-one commitment for a queried object. The strongest method story is therefore not "noun penalty for CHAIR + yes/no bias for POPE", but evidence-calibrated object commitment: accept, defer, rewrite, or reject an object claim according to visual evidence, uncertainty, object rank, and cumulative risk.

POPE is already stable above CoFi. CHAIR now has several 120-sample all-metric passes, but full-run stability and mechanism proof remain the main open problems.

## 2. Current strongest metrics

| Method / run | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Length ↑ | POPE random ↑ | POPE popular ↑ | POPE adversarial ↑ | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CoFi target | 18.1 | 6.1 | 65.2 | 55.7 | 90.33 | 87.67 | 81.67 | Target line |
| `exp251` sequential hazard anchor | 12.6 | 4.753 | 56.433 | 41.812 | 90.43 | 87.70 | 81.93 | Low hallucination + POPE pass, but Recall/Length fail |
| `exp647/648` high-recall 120 | 16.667 | 5.838 | 66.240 | 68.292 | - | - | - | All CHAIR metrics pass at 120, but trajectory overlaps old hard-veto runs |
| `exp672` late-only rank-2 wallet 120 | 16.667 | 5.838 | 66.240 | 68.292 | - | - | - | Current CHAIR score lead; still needs mechanism proof |
| `exp676/677` rank-2 wallet 120 | 16.667 | 5.849 | 65.985 | 68.233 | - | - | - | All CHAIR metrics pass; high caption overlap with older runs |
| `exp657` active wallet finality 120 | 16.667 | 5.714 | 64.962 | 68.258 | - | - | - | Best paper-facing active-wallet trace, but Recall misses by about 0.24 |
| `exp581` POPE detector-calibrated | - | - | - | - | 91.63 | 89.00 | 83.67 | Stable POPE pass |
| `pope_seqrisk_horizon1_confirm_20260531` | - | - | - | - | 91.73 | 89.00 | 83.70 | Current POPE lead, all splits above CoFi |

Important nuance: the current best CHAIR *score* candidates (`exp672/676/677`) are not yet the strongest *mechanism* candidates. Their 120 metrics pass CoFi, but caption overlap with older `exp647/594`-style trajectories is very high and active wallet decisions are sparse. The best mechanism signal remains the active-wallet/finality family, especially the corrected late-only rank-2 direction, but it needs claim-trace evidence and larger/full stability.

## 3. Mechanisms already validated as useful

| Mechanism | Evidence | Scientific interpretation | Remaining caveat |
|---|---|---|---|
| Sequential object commitment risk | `exp251` lowered CHAIRs/CHAIRi strongly; object-order diagnostics show hallucination rises after early object commitments | CHAIR hallucination is not just long text; it is risky expansion of the object set | Early versions were too conservative and hurt Recall/Length |
| Object order / relative position as risk signals | Diagnostics repeatedly show object-order and order-position features are more predictive than raw attention | Later or second-plus object claims need stricter evidence calibration | Object-order alone as a fixed threshold fails at full scale |
| Visual evidence calibration for POPE | `exp581` and `pope_seqrisk_horizon1_confirm_20260531` pass all splits | POPE false positives are reducible by calibrating yes commitment against visual evidence | Need to present as horizon-one version of the same CHAIR mechanism |
| High-recall self-ledger / visual rescue base | `exp490/647/648/672` reach high Recall/Length at 120 | Low hallucination does not require short captions | Without robust risk control, full or larger partials can drift |
| Guardrailed wallet finality | `exp657` has real `seq_reject` / finality behavior and nearly passes all CHAIR metrics | Budget rejection can become a paper-facing active mechanism | Recall is slightly low; later variants often became too conservative or inactive |
| Corrected late-only wallet hypothesis | Correcting `CLAIM_REJECT_VOTE_THRESHOLD=3` restored `exp657`-style behavior; `exp672` improved early Recall while keeping CHAIRi below target | Protect early object commitments, apply wallet decisions only to later object drift | 120 score passes but active-wallet evidence remains weak due to high overlap / sparse rejects |

## 4. Failed routes and why they failed

| Route | Representative results | Failure reason | Lesson |
|---|---|---|---|
| Constant noun penalty | `exp181`: CHAIRs `17.8`, CHAIRi `6.66`, Recall `60.446`; POPE below target | Useful friction but too blunt; cannot protect true objects while suppressing false ones | Treat as probe, not final method |
| SD uncond / direct SD combination | `exp182`: worse CHAIRs/CHAIRi than constant penalty | Direct diffusion score combination did not selectively target bad object commitments | Need object-level evidence, not global add-on |
| Hard object cap / boundary | `exp275-278`: lower hallucination but Recall/Length low or CHAIRi marginal | Removes late objects but also suppresses true coverage and can shift errors earlier | Hard stopping is not a publishable control policy |
| Soft EOS / natural stopping | `exp279-282`: CHAIRs around `21.4`, CHAIRi around `7.8` | Did not produce safe long captions; returned to high-hallucination trajectory | Length control alone is not the mechanism |
| Whole-sequence VCD | `exp283-286`: CHAIRs `22-25`, CHAIRi `8+` | Global visual contrast increases or redirects object mentions | Use visual-dependence as local evidence, not full decoding mode |
| Static prior word friction | `exp287-290`: CHAIRi `7.55`, Recall `51.72` | Scene-prior words are informative but static penalties hurt true objects | Prior-risk is diagnostic; controller needs per-image evidence |
| Attention gate | attention AUC roughly weak / near chance in notes | Last-layer image attention does not reliably distinguish hallucinated objects | Do not build main method around raw attention |
| Early CLIP/object-order fixed thresholds | `exp593/594` pass at 120; `exp595/596` full fail at `22.2 / 7.4-7.5` | Thresholds overfit early sample and do not control long-tail object drift | Need calibrated cumulative risk or selective policy |
| Detector hard veto for CHAIR | `exp576/577` full partials miss CHAIRi | Detector absence is brittle for caption nouns, small objects, synonyms | Detector should be positive witness / rescue, not hard absence oracle |
| Ledger/evidence prompt as main solution | evidence prompt variants often Recall `49-57` or short Length | Over-conservative visual planning under-mentions true objects | Ledger is useful as evidence feature, not as hard allow-list |
| Pure no-hard-veto wallet | `exp653` worsened hallucination while preserving Recall | Wallet alone did not catch obvious unsupported claims | Need guardrail + wallet, not wallet-only |
| Too-aggressive finality / ledger-missing-only variants | `exp662-665` around 56 samples: CHAIRs `10.7`, CHAIRi `3.7-4.5`, Recall `60.7-61.8` | Strong hallucination suppression but unacceptable Recall loss | Finality must be calibrated, delayed, or paired with selective rewrite |

## 5. Current bottleneck

The bottleneck has shifted from "can we beat a metric locally?" to "can we prove and stabilize a unified mechanism?"

Key issues:

1. **Full-run CHAIR stability.** Several 120-sample runs pass all CHAIR targets, but full or larger partials can degrade sharply. Example: `exp652` looked strong at 145 samples (`15.9 / 5.2 / 66.7 / 68.7`) but failed by 220 (`20.909 / 7.101 / 67.560 / 68.905`).
2. **Mechanism activation.** Some all-pass CHAIR runs have high caption overlap with old hard-veto trajectories and very sparse `seq_reject`, so they are valid score candidates but weak method evidence.
3. **Recall-vs-finality trade-off.** Strong wallet finality suppresses hallucination but often drops Recall; weak or delayed finality preserves Recall but may become inactive.
4. **Unified presentation pressure.** POPE success is convincing, but the paper story must show that the same object-commitment risk principle governs CHAIR, not that POPE uses a separate detector yes/no trick.
5. **Evidence calibration.** Current thresholds/costs are manually swept. A stronger method needs calibration logic, reliability curves, or constrained policy selection rather than another hand-tuned threshold.

## 6. Next high-innovation directions

| Priority | Direction | Concrete next validation | Why it is innovative / useful |
|---|---|---|---|
| P1 | Calibrated late-only object-risk wallet | Continue corrected rank-2/rank-3 variants, but require claim-trace proof: nonzero late `seq_reject`, lower hallucination among rejected buckets, and caption divergence from `exp647/594` | Directly matches the unified CHAIR-as-sequence / POPE-as-horizon-one story |
| P1 | Learn-then-test / conformal-style risk calibration | Build offline object-commitment tables from existing logs; choose wallet thresholds/costs under constraints: CHAIRi <= 6.1, Recall >= 65.2, POPE all splits > CoFi | Moves beyond ad hoc threshold sweeps and gives a paper-facing risk-control principle |
| P2 | Selective preserve-rewrite instead of deletion | For rejected late object claims, rewrite locally while preserving length and avoiding new unsupported nouns; compare against current finality-only runs | Solves the Recall-vs-finality trade-off by routing risky commitments instead of simply suppressing them |
| P2 | Value-of-information visual probe | Trigger detector / local CLIP / counterfactual probe only near wallet boundary; use detector as positive witness, not hard veto | Makes extra visual evidence adaptive and shared across CHAIR/POPE |
| P2 | Evidence competition / knockoff margin as soft cost | Add candidate-vs-plausible-negative evidence margin into wallet cost, especially for common co-occurrence objects | Targets POPE popular/adversarial false positives and CHAIR scene-prior hallucinations without becoming a hard veto |
| P3 | Mechanism-first reporting | Always report object-rank hallucination, ledger-supported vs missing, rescue blocked/allowed, caption overlap, and FP/FN changes | Prevents mistaking a score-only replay for a new method |

## 7. Recommended immediate decision rule

Treat the next CHAIR candidate as a true lead only if it passes both gates:

| Gate | Requirement |
|---|---|
| Metric gate | CHAIRs `<18.1`, CHAIRi `<=6.1`, Recall `>=65.2`, Length `>=55.7`; POPE remains above `90.33 / 87.67 / 81.67` |
| Mechanism gate | Active object-risk wallet decisions are visible in traces; improvements are not merely a `119/120` caption replay of older hard-veto trajectories |

Short version: **the most promising research direction is a calibrated, late-only sequential object-risk wallet with selective rewrite / visual-probe rescue.** POPE already validates the horizon-one form; CHAIR needs stable full-run evidence that the active wallet, not just a fixed hard threshold, controls risky later object commitments while preserving Recall.
