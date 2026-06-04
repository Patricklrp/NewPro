# Cross-Domain Idea Notes - 2026-05-31

Scope: only side-channel reading and documentation. No code changes and no GPU experiments are launched by this note.

Current experimental constraints:

- Unified mechanism: CHAIR should be treated as a sequence of generated object commitments; POPE should be treated as the horizon-one queried-object commitment.
- CHAIR target region: `CHAIRs < 18.1`, `CHAIRi <= 6.1`, `Recall >= 65.2`, `Length >= 55.7`.
- POPE target region: random `> 90.33`, popular `> 87.67`, adversarial `> 81.67`, preferably with +1 to +2 points.
- Current empirical lesson: fixed object-order CLIP thresholds looked good at 120 samples but failed at full-500. The more promising route is an evidence-calibrated sequential object-risk wallet: not blunt noun friction, but a calibrated accept/defer/verify policy over object commitments.

## 1. Learn-Then-Test / Conformal Risk-Control Wallet

| Field | Paper / direction |
|---|---|
| Calibration / conformal risk control | [Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control](https://arxiv.org/abs/2110.01052); [Conformal Risk Control](https://arxiv.org/abs/2208.02814) |

**Transferable mechanism**

Use a held-out calibration set to choose the object-commitment policy that satisfies explicit risk constraints. Instead of picking `0.78`, `0.79`, or wallet costs by intuition, define a family of policies and select the least conservative one that keeps hallucination risk below target while enforcing coverage constraints.

For this project, the policy parameter can be a small tuple:

- CLIP-risk cost slope.
- object-order cost.
- ledger-supported discount.
- counterfactual-lift rescue discount.
- optional detector/knockoff witness feature.

The calibration objective should be multi-risk rather than one metric:

- CHAIR: minimize `CHAIRi`, subject to `Recall >= 65.2` and `Length >= 55.7`, with `CHAIRs < 18.1`.
- POPE: keep all three split accuracies above target; track false-positive rate especially on popular/adversarial.

**How it lands on CHAIR + POPE**

- CHAIR: each novel object noun is a commitment. The wallet decides whether to accept, defer, verify, or rewrite only that object claim.
- POPE: the queried object is the same commitment with `object_order = 1`. The same score/policy decides whether a yes commitment is sufficiently supported.
- The paper story becomes calibration of object-commitment risk, not benchmark-specific thresholding.

**Minimal experiment design**

1. Build an offline commitment table from existing logs before changing online decoding:
   - CHAIR rows: `image_id`, object, `object_order`, CLIP risk, ledger hit, counterfactual lift if logged, detector score if available, knockoff margin if available, grounded/hallucinated label.
   - POPE rows: queried object, CLIP risk, yes/no margin, detector score, split, answer label.
2. Split into calibration/evaluation by image id.
3. Sweep wallet parameters offline and select policies by constrained calibration.
4. Only then run one online CHAIR 120-sample confirmation and one POPE sanity bracket.

**Expected risk**

- Formal conformal guarantees will be weak if calibration distribution differs from POPE adversarial/popular or from CHAIR generated object distribution.
- Reviewers may attack cross-benchmark calibration if the same threshold is not actually shared. The safe framing is "calibrated risk-control principle with shared object-evidence features", plus reliability curves per benchmark.

**Priority: P1.** This is the cleanest paper-facing wrapper around the current risk-wallet route.

## 2. Online FDR / Alpha-Wealth Object Wallet

| Field | Paper / direction |
|---|---|
| Sequential decision / online multiple testing | [SAFFRON: an adaptive algorithm for online control of the false discovery rate](https://arxiv.org/abs/1802.09098); LORD / alpha-investing online FDR |

**Transferable mechanism**

Treat every novel object commitment as an online discovery. The model starts with finite "visual trust wealth". A new object spends wealth; a visually well-supported object can earn some wealth back; repeated or ledger-supported objects are cheap. This is a principled replacement for manually increasing penalties with text length.

Object-cost sketch:

- high CLIP risk: spend more.
- second-plus novel object: spend more.
- ledger-supported object: spend little.
- positive counterfactual visual lift: discount cost or earn back wealth.
- knockoff margin positive: discount cost.
- weak/no evidence and late position: spend enough to trigger defer/rewrite.

**How it lands on CHAIR + POPE**

- CHAIR: online sequence of object discoveries, exactly matching the alpha-wealth abstraction.
- POPE: a one-test case. The queried object either spends the initial wealth and is accepted as "yes", or fails the budget and becomes "no".
- A single wallet can report both running CHAIR object-risk usage and POPE horizon-one risk usage.

**Minimal experiment design**

Use existing CHAIR env vars first:

```bash
CLAIM_SEQ_BUDGET=True
CLAIM_SEQ_BUDGET_START_AFTER=2
CLAIM_SEQ_BUDGET_ALPHA=3.0
CLAIM_SEQ_BUDGET_MISSING_COST=0.45
CLAIM_SEQ_BUDGET_LEDGER_COST=0.05
CLAIM_SEQ_BUDGET_LATE_COST=0.04
CLAIM_SEQ_BUDGET_REWARD=0.18
CLAIM_SEQ_BUDGET_MIN_LIFT=1
CLAIM_SEQ_BUDGET_LIFT_GAP_COST=0.35
```

Key test should be acceptance-only or very light decoding-time friction, because recent runs suggest generation-time noun friction often causes Recall collapse. If the current code cannot cleanly separate "acceptance-only budget" from decoding penalty in all modes, the smallest code change is to let the wallet log and post-filter commitments without modifying logits.

For POPE, a small code adapter should expose the same wallet formula as a yes/no bias mode:

- `object_order = 1`
- no running wealth history beyond the queried object
- same evidence score components
- output diagnostics: spend, remaining wealth, accept/reject reason

**Expected risk**

- The p-value/FDR analogy is not mathematically exact because object claims are dependent and scores are not calibrated p-values.
- If costs are too high, Recall drops; if too low, CHAIRi remains above target. This route needs calibration, not more ad hoc sweeping.

**Priority: P1.** This is the strongest "sequential object-risk wallet" mechanism and matches the user's desired framing.

## 3. Selective Prediction as Accept / Defer / Verify, Not Reject

| Field | Paper / direction |
|---|---|
| Selective prediction / reject option | [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html); selective classification with a reject option |

**Transferable mechanism**

Selective prediction says a model should only make a prediction when expected risk is low. The key adaptation is that caption generation cannot simply abstain: rejecting too many object nouns destroys Recall/Length. Therefore the action space should be:

- accept object commitment;
- defer the object and continue with attributes/relations/scene context;
- verify using extra visual evidence only in the uncertain band;
- close the sentence if the risk wallet is nearly depleted.

This changes the method from "delete hallucinated nouns" to "route risky commitments into safer language acts".

**How it lands on CHAIR + POPE**

- CHAIR: a risky second/third object does not have to be replaced by awkward text or deleted. It can be deferred into non-object continuation, preserving caption length through attributes, actions, spatial relations, or already accepted objects.
- POPE: the same accept/defer boundary becomes yes/no. During development, an abstain band can be logged, then mapped to verification or conservative no for final POPE scoring.

**Minimal experiment design**

Existing flags can test a rough version:

```bash
CLAIM_REWRITE_CAPTION=True
CLAIM_REWRITE_ONLY_WHEN_REJECTED=True
CLAIM_REWRITE_PRESERVE_LENGTH=True
CLAIM_ENFORCE_FORBIDDEN=True
CLAIM_ENFORCE_MODE=sentence
CLAIM_CLIP_VETO=True
CLAIM_CLIP_VETO_OBJECT_ORDER_START=2
```

But the cleaner minimal code change would be small:

- add a rewrite prompt specifically for "preserve length without adding new object nouns";
- log whether the model substituted a new object, described accepted objects, or closed the sentence;
- expose the same selective band in POPE as `accept_yes`, `verify`, or `answer_no`.

**Expected risk**

- Rewrite can introduce new hallucinated nouns unless forbidden-object enforcement is reliable.
- If "defer" behaves like early stopping, Length may fall below target.
- POPE has no abstain option in final scoring, so the abstain/verify band must be collapsed consistently.

**Priority: P2.** Very useful if the wallet suppresses hallucination but Recall/Length are still unstable.

## 4. Budgeted Value-of-Information Visual Probe

| Field | Paper / direction |
|---|---|
| Budgeted decoding / active perception | [Deep Active Object Recognition by Joint Label and Action Prediction](https://arxiv.org/abs/1512.05484); early-exit / adaptive inference / value-of-information decision making |

**Transferable mechanism**

Do not spend extra visual compute on every object. A commitment should trigger an extra probe only if the expected value of information is high: the current evidence is close enough to the accept/reject boundary that one more check can change the decision.

Useful probes in this codebase:

- counterfactual visual-lift verification;
- CLIP local grid evidence;
- OWL-ViT detector score as positive witness;
- knockoff margin against plausible absent objects.

**How it lands on CHAIR + POPE**

- CHAIR: late or second-plus novel object commitments in the ambiguity band get one extra visual probe. Clear true objects pass without overhead; clear false objects are blocked cheaply.
- POPE: popular/adversarial questions are exactly where VOI should trigger, because the language prior says "yes" but visual evidence may be weak.
- Same mechanism: "probe only when the object-risk wallet is near the decision boundary."

**Minimal experiment design**

First do replay diagnostics, not GPU experiments:

1. From existing logs, estimate an ambiguity band for CLIP risk / wallet spend, for example top 20-30% closest to the accept boundary.
2. Measure whether errors are enriched inside that band.
3. If yes, implement a small gating condition:
   - call detector/counterfactual/knockoff only inside the band;
   - log probe cost and decision flip.

Possible current rough config for later online test:

```bash
CLAIM_RESCUE_COUNTERFACTUAL_LIFT=True
CLAIM_RESCUE_COUNTERFACTUAL_APPLY_TO=ledger_supported
CLAIM_DETECTOR_RESCUE=True
CLAIM_DETECTOR_RESCUE_APPLY_TO=ledger_supported
CLAIM_DETECTOR_VETO=False
CLIP_LOCAL_VERIFY=True
```

The important missing small code change is the ambiguity-band trigger. Without it, always-on probing either costs too much or becomes a hard detector/verifier route that prior CHAIR runs found brittle.

**Expected risk**

- If the ambiguity band is too wide, this becomes expensive and unstable.
- If too narrow, it misses the harmful commitments.
- Detector misses can hurt rare/small object Recall, so detector should be a positive witness or one feature, not a hard veto.

**Priority: P2.** Best used as a rescue layer on top of the calibrated wallet.

## 5. Negative-Control / Knockoff Evidence Competition

| Field | Paper / direction |
|---|---|
| Negative controls / controlled variable selection | [Model-X Knockoffs](https://arxiv.org/abs/1610.02351); negative-control testing |

**Transferable mechanism**

A candidate object should not be accepted because it merely fits the scene prior. It should have more image-specific evidence than plausible absent alternatives. This directly targets POPE popular/adversarial false positives and CHAIR co-occurrence hallucinations.

The score is relative:

```text
object_evidence_margin = evidence(candidate_object) - max evidence(knockoff_objects)
```

This margin should not act as a hard veto by itself. It should be a wallet feature or budget cost.

**How it lands on CHAIR + POPE**

- CHAIR: when the caption wants to introduce a new object such as chair/table/cup, compare it against co-occurrence or semantic knockoffs before spending wallet wealth.
- POPE: the queried object is tested against its knockoff group. Popular/adversarial false positives should have weaker margins than truly visible objects.
- Same mechanism: an object commitment must beat plausible negative controls.

**Minimal experiment design**

Use existing hooks softly:

```bash
CLAIM_KNOCKOFF_VETO=False
CLAIM_KNOCKOFF_BUDGET_COST=0.20
CLAIM_KNOCKOFF_BUDGET_MARGIN=0.012
CLAIM_KNOCKOFF_MAX=4
CLAIM_KNOCKOFF_MIN_RISK=0.0
```

Small code changes that would make it cleaner:

- support `CLAIM_KNOCKOFF_APPLY_TO=late_or_missing` if not already fully supported;
- log knockoff margin for every CHAIR object commitment;
- add the same margin into POPE's detector-calibrated yes/no commitment score.

**Expected risk**

- Bad knockoff groups can over-penalize true objects or do nothing.
- Relative CLIP evidence can still reflect scene compatibility rather than object presence.
- This should be paired with calibration and visual-lift/detector witnesses.

**Priority: P3.** Useful as a feature inside P1/P2, especially for POPE popular/adversarial, but not strong enough as the whole method.

## Recommended Order

1. **P1 first: calibrated wallet replay.** Build the commitment-level table and select wallet policies under CHAIR and POPE constraints. This gives the strongest paper story and prevents more blind threshold sweeps.
2. **P1/P2 online confirmation: alpha-wealth wallet with acceptance-only or very light decoding friction.** Recent logs suggest Recall survives when generation itself is not over-frictioned.
3. **P2 rescue: add selective verify/defer only near the wallet boundary.** This is the most plausible way to recover late true objects while keeping CHAIRi down.
4. **P3 feature: add knockoff margin as a soft budget cost.** Use it to target POPE popular/adversarial and CHAIR co-occurrence hallucination, but avoid hard knockoff veto.

## What Not To Do Next

- Do not run another fixed object-order threshold sweep as the main route; full-500 results already showed poor scaling.
- Do not use OWL-ViT absence as a hard CHAIR veto; detector brittleness hurts Recall.
- Do not use ledger-guided prompting as the main solution; recent partials suggest it under-mentions true objects and damages Recall.
- Do not optimize CHAIRi alone. A publishable route must keep Recall/Length and transfer to all POPE splits.
