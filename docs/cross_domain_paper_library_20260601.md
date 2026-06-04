# Cross-Domain Paper Library for Unified Object-Commitment Hallucination Control

Updated: 2026-06-01 14:31 CST

## Why This Library

The current project needs a method that is not benchmark-specific: CHAIR long captioning and POPE yes/no probing should both be explainable as object-commitment decisions under visual evidence. The papers below are not meant to be copied directly. They are useful because they suggest mechanisms that can be translated into our setting.

## High-Priority Papers

| Paper | Source | Useful Mechanism | How It Maps to Our Method |
|---|---|---|---|
| Conformal Object Detection by Sequential Risk Control | https://arxiv.org/abs/2505.24038 | Sequential risk allocation over structured visual predictions. | Supports the "risk wallet" framing: CHAIR is a sequence of object commitments; POPE is one horizon-one commitment. Useful for turning heuristic budget into a calibrated risk-control story. |
| What Makes "Good" Distractors for Object Hallucination Evaluation in LVLMs? | https://arxiv.org/abs/2508.06530 | Image-specific hard distractors selected by CLIP-like behavior. | Directly motivates the `knockoff` / negative-control branch: unsupported object claims should be penalized more if their visual evidence margin over confusable absent objects is small. |
| Mitigating Hallucination in LVLMs via Adaptive Attention Calibration | https://arxiv.org/abs/2505.21472 | Confidence-aware visual-token attention calibration; addresses visual-to-text modality drift over generation. | Supports the hypothesis that long generation loses visual grounding. Could inspire a future attention-derived risk feature that increases wallet cost when text attention dominates visual evidence. |
| Generate, but Verify: Reducing Hallucination in VLMs with Retrospective Resampling | https://arxiv.org/abs/2504.13169 | On-the-fly verification and resampling rather than post-hoc deletion. | Useful if hard finality hurts Recall: generate candidate object commitment, verify visually, then selectively resample or rewrite only the risky local span. |
| Mitigating Object Hallucinations in LVLMs via Attention Imbalance Rectification | https://arxiv.org/abs/2603.24058 | Visual/text attention imbalance as an online hallucination signal. | Useful for replacing pure length heuristics with an attention-drift risk feature: late object commitments cost more only when visual grounding has weakened. |
| AdaVBoost: Token-Level Adaptive Visual Attention Boosting | https://arxiv.org/abs/2602.13600 | Token-level visual attention reinforcement. | Suggests a stronger control surface than noun-logit penalty: when the wallet detects a risky object commitment, boost visual evidence for that token instead of only suppressing text prior. |
| Geometry-Calibrated Conformal Abstention for Language Models | https://arxiv.org/abs/2604.27914 | Calibrated abstention using confidence geometry. | Cross-domain motivation for "defer/close/verify" actions: CHAIR should not always emit another object, and POPE should abstain from yes when evidence geometry is weak. |
| Conformal Selective Prediction with General Risk Control | https://arxiv.org/abs/2603.24704 | Trust/abstain decisions with controlled risk on accepted predictions. | Gives a cleaner statistical language for our accept/defer/repair controller: accepted object commitments should have bounded hallucination risk, while uncertain commitments are deferred or repaired. |
| Conformal Language Modeling | https://arxiv.org/abs/2306.10193 | Calibrates stopping and rejection rules for generative outputs; also identifies correct sub-components such as phrases or sentences. | Strong theoretical support for treating each generated object phrase as an independently checkable commitment. Maps cleanly to CHAIR as a growing set of accepted object claims and POPE as a one-claim acceptance test. |
| Non-Exchangeable Conformal Language Generation with Nearest Neighbors | https://arxiv.org/abs/2402.00707 | Token-level calibrated prediction sets under non-exchangeable generation conditions. | Useful for replacing fixed late penalties with an image/prefix-conditioned calibration rule: the allowed next-object set should shrink only when similar prefixes indicate high hallucination risk. |
| Large Language Model Validity via Enhanced Conformal Prediction Methods | https://arxiv.org/abs/2406.09714 | Claim filtering with adaptive guarantees; tries to preserve useful correct claims while controlling factual risk. | Directly matches the current Recall/Length problem: we need risk control that does not delete too many true objects. This supports a softer wallet that spends more budget for uncertain claims instead of hard rewrite/deletion. |
| Selective "Selective Prediction": Reducing Unnecessary Abstention in Vision-Language Reasoning | https://arxiv.org/abs/2402.15610 | When a VLM is uncertain, gather additional visual evidence instead of abstaining too often. | Directly supports the `exp696` direction: do not simply suppress or rewrite; first ask whether a low-confidence object can be rescued by independent evidence, preserving Recall and Length. |
| Evaluating Object Hallucination in Large Vision-Language Models / POPE | https://arxiv.org/abs/2305.10355 | Object existence probing; co-occurrence-prior false positives. | Provides the benchmark-level justification that CHAIR and POPE are both object-existence commitment problems. |

## Ideas To Validate Next

1. Negative-control margin wallet
   - Mechanism: for each generated candidate object, compare CLIP evidence for the object against semantically close knockoffs. Small positive margin means the object is not visually distinctive enough, so it consumes more sequential risk budget.
   - Current experiment: `exp682_late_rank2_knockoff_budget_thr3`.
   - Expected win condition: nonzero meaningful wallet decisions or caption divergence while preserving `Recall >= 65.2` and `Length >= 55.7`.

2. Attention-drift risk feature
   - Mechanism: hallucination risk should rise when generation gets longer and the model relies less on image tokens. This can become a continuous budget cost rather than a hard stop.
   - Practical first step: run attention diagnostics on a small CHAIR subset comparing correct vs hallucinated object commitments from `exp672/676/679/680`.
   - Paper value: makes the "risk grows with text length" claim mechanistic instead of only empirical.

3. Retrospective local resampling
   - Mechanism: when the wallet flags a late unsupported object, do not delete the whole claim; resample the local phrase or sentence under a verified-object constraint.
   - Practical first step: revisit `CLAIM_REWRITE_ONLY_WHEN_REJECTED=True`, but make it local and length-preserving, not full-caption shortening.
   - Paper value: stronger than a penalty trick because the method has a detection-and-repair loop.

4. Calibration curve / conformal-style budget
   - Mechanism: estimate object-commitment risk as a calibrated function of rank, CLIP risk, verifier vote gap, counterfactual lift, and knockoff margin.
   - Practical first step: use completed runs to fit or grid a monotonic risk score offline, then plug it into the wallet.
   - Paper value: can be written as sequential risk control rather than hand-tuned thresholds.

5. Attention-drift wallet cost
   - Mechanism: each object commitment gets a cost from object rank plus a visual-grounding drift signal. This is softer than fixed early/late stops and should preserve Recall/Length better than `exp689`.
   - Practical first step: enable attention diagnostics on a 50-100 sample subset for one good branch and one failed long branch, then test whether hallucinated nouns have lower visual-token reliance at the moment of commitment.
   - Paper value: makes "hallucination risk increases with text length" mechanistic: risk grows when textual self-conditioning dominates visual evidence.

## Current Read

The alpha-only late wallet is numerically strong but mechanistically thin because it often reproduces old trajectories. The most promising next paper-facing route is a calibrated evidence-margin wallet: visual evidence, counterfactual lift, verifier vote gap, object rank, and knockoff margin jointly determine whether a new object commitment is accepted, delayed, or repaired. This keeps one principle across CHAIR and POPE.
