# Sidecar Two-Week Summary - 2026-06-01

Scope: sidecar reading only. No code changes and no GPU experiments were launched. Sources reviewed: `docs/experiment_iteration_log.md`, `docs/two_week_experiment_progress_20260531.md`, `docs/cross_domain_idea_notes_20260531.md`, CHAIR/POPE launch and summarization scripts, recent `logs/auto_iter/*/summary.json`, and current partial CHAIR summaries through the early 2026-06-01 runs.

## 1. Executive judgment

The last two weeks moved the project from benchmark-level tuning toward a coherent object-commitment risk-control story.

The strongest unified explanation is:

- CHAIR long captions are a sequence of object commitments. Hallucination risk rises when the model keeps adding visually weak, especially second-plus or later, object claims.
- POPE is the horizon-one version of the same problem. The queried object is a single object commitment; popular/adversarial errors are mostly over-trusted yes commitments under weak visual evidence.
- Therefore the method should not be "CHAIR noun trick + POPE yes/no trick". It should be an evidence-calibrated object-commitment controller with the same conceptual score: visual support, uncertainty / margin, object order or horizon, and cumulative risk.

Current scorecard:

- POPE is now stable above CoFi with detector-calibrated horizon-one object commitment:
  - `pope_seqrisk_horizon1_confirm_20260531`: random `91.73`, popular `89.00`, adversarial `83.70`.
  - CoFi targets are `90.33 / 87.67 / 81.67`, so margins are about `+1.40 / +1.33 / +2.03`.
- CHAIR has not yet delivered a full-500 stable all-metric pass:
  - Best high-recall 120 anchor: `exp647/648`, `16.667 / 5.838 / 66.240 / 68.292`, all above CHAIR CoFi targets.
  - But this overlaps almost exactly with earlier object-order/CLIP trajectories and did not prove the new wallet was the active decision-maker.
  - Full replay `exp652` initially looked good but degraded by 220 samples to `20.909 / 7.101 / 67.560 / 68.905`, repeating the full-run failure pattern.
  - Best paper-facing active-wallet 120 so far is `exp657`: `16.667 / 5.714 / 64.962 / 68.258`. It has real `seq_reject` / wallet-finality behavior and beats CHAIRs, CHAIRi, Length, but misses Recall by about `0.24`.
  - Current rank/ledger-gated finality variants are the right immediate follow-up: `exp660/661` at 56 samples are `12.5 / 5.021 / 66.474 / 67.589`, still early but directionally promising.

Bottom line: POPE can already support the unified story. CHAIR needs one more validation layer: preserve the active wallet/finality mechanism of `exp657`, but recover the small Recall gap without reverting to an inactive hard-threshold trajectory.

## 2. What was learned

### Constant penalty was a useful probe, not the method

`exp181` showed a small noun penalty can reduce CHAIRs to `17.8`, but CHAIRi stayed at `6.66`, Recall at `60.446`, and POPE did not pass. This means weak object friction is a real signal, but constant logit pressure is too crude for a paper-quality method.

Direct SD uncond additions and early margin gates failed or worsened item hallucination. That pushed the project away from "more penalty" and toward "when is the object commitment visually justified?"

### Sequential risk is the real CHAIR phenomenon

The important diagnostic is object-order risk, not raw token position or generic length:

- Full high-recall replay `exp580` failed at `22.200 / 7.541 / 67.580 / 68.490`.
- Object-order analysis showed first-object hallucination stayed low, while later object claims rose sharply. In one diagnostic, the hallucination rate rose from about `4.3%` at object 1 to `15.9%` at object 2, `20.1%` at object 3, and much higher in the tail.
- Attention-based diagnostics were weak or negative; last-layer image attention was not a reliable hallucination discriminator.

This supports "sequential object commitment risk" more than "attention is low" or "caption is too long".

### High Recall is possible, but fixed thresholds do not scale

`exp490/582` and `exp593/594/647/648` showed 120-sample all-metric CHAIR passes around `16.667 / 5.8 / 66.x / 68.x`. This is valuable because it proves low hallucination does not require short captions.

However, full or larger partials repeatedly broke:

- `exp595/596` full object-order gates: CHAIRs about `22.2`, CHAIRi about `7.4-7.5`.
- `exp652` strict replay: strong at 145 samples (`15.9 / 5.2 / 66.7 / 68.7`), then failed by 220 samples (`20.909 / 7.101 / 67.560 / 68.905`).

The failure mode is not lack of a good operating point at 120; it is lack of robust control over long-tail, later object commitments.

### POPE is now the cleaner success case

Detector-calibrated soft overtrust / object-commitment control is reproducible on POPE:

- `exp581`: random `91.63`, popular `89.00`, adversarial `83.67`.
- `pope_seqrisk_horizon1_confirm_20260531`: random `91.73`, popular `89.00`, adversarial `83.70`.

This is important scientifically because POPE is not being solved by caption shortening. It validates the same mechanism in a one-step form: a yes commitment should be weakened when the queried object lacks calibrated visual support.

## 3. Most worthwhile cross-domain idea to verify next

The highest-value next idea is:

**Guardrailed, calibrated sequential object-risk wallet with ledger/rank-gated finality.**

Why this, rather than another threshold sweep:

- It naturally unifies CHAIR and POPE:
  - CHAIR: a running wallet over sequential object commitments.
  - POPE: the same wallet with one queried-object test.
- It explains both successes and failures:
  - Constant penalty = weak global commitment friction.
  - `exp251` = too conservative sequential risk control; low hallucination but short / low Recall.
  - `exp490/647` = high-recall base with visual support, but insufficient full-run risk control.
  - `exp657` = real active wallet/finality mechanism, nearly all-metric pass, but slightly too recall-costly.
  - POPE success = horizon-one calibrated object-commitment control.
- It avoids benchmark-specific tricks if written as one policy:
  - score object evidence;
  - spend budget for weak / late / unsupported commitments;
  - allow visually supported commitments cheaply;
  - make budget rejection final only for the risky subset where rescue is likely to reintroduce hallucination.

The concrete next validation should focus on the current `exp662/663` family or a very close successor:

- Keep the high-recall self-ledger / rescue base.
- Keep the hard visual guardrail for obvious unsupported claims; pure no-hard-veto wallet was too weak (`exp653` degraded hallucination).
- Keep active wallet finality, because `exp657` is the first 120 result with real wallet behavior.
- Restrict finality to `ledger_missing` and/or later object ranks, because `exp657` missed Recall by only `0.24`, likely from blocking rescue of some true objects.
- Judge success only if the run both:
  - beats CoFi on CHAIRs `<18.1`, CHAIRi `<=6.1`, Recall `>=65.2`, Length `>=55.7`;
  - shows nontrivial `seq_reject` / finality traces that differ from the old inactive `exp594/647` trajectory.

## 4. Recommended evidence package

To make this publishable rather than just a scoreboard improvement, the next report should include:

- CHAIR full or at least larger partial stability curve: 120, 220, 500 if possible.
- Object-order hallucination rate before/after: object 1, 2, 3, 4, 5+.
- Wallet trace summary:
  - accepted vs rejected object claims;
  - ledger-supported vs ledger-missing;
  - rank of rejected claims;
  - rescue blocked by finality vs allowed;
  - hallucinated rate among each bucket.
- Caption overlap against `exp594/647`: if captions remain 119/120 identical, the wallet is not yet the method.
- POPE alignment table:
  - same object evidence variables mapped to horizon-one;
  - FP reduction and TP-to-FN cost;
  - yes_ratio and recall, not only accuracy.

## 5. Decision rule

The next method should be considered a true lead only if it satisfies both metric and mechanism criteria:

1. Metrics: all CHAIR targets and all POPE targets beat CoFi, preferably with POPE retaining the current `+1` to `+2` margin.
2. Mechanism: CHAIR improvements come from active, logged object-risk wallet decisions, not from an old fixed hard-veto trajectory.
3. Transfer story: the same object-commitment risk principle explains CHAIR long-text and POPE probe behavior; benchmark-specific calibration is allowed only as light horizon/output calibration, not as separate methods.

## 6. One-sentence conclusion

The best next bet is not another CHAIR-specific threshold or POPE-specific yes/no bias, but a calibrated object-commitment risk wallet: POPE already validates the horizon-one version, while CHAIR now needs ledger/rank-gated wallet finality to keep the real active-risk mechanism of `exp657` and recover the small Recall gap without returning to inactive fixed-threshold behavior.
