# Evidence Wallet Algorithm: Multi-Evidence Risk Collection and Sequential Object Commitment Control

Date: 2026-06-02

This document describes the multi-evidence collection mechanism and the risk-wallet algorithm used for object commitment control. It focuses on how each risk signal is obtained, how it is converted into a cost, and how the wallet accepts or rejects object claims.

The current method is benchmark-agnostic at inference time: object claims are extracted as open-vocabulary object mentions from the caption or query. COCO/CHAIR object mapping is only an evaluation-side adapter for CHAIR scoring and is not used to decide which claims are verified.

## 1. Core View

Multimodal hallucination is treated as unsupported visual object commitment.

For CHAIR, a generated caption is viewed as an ordered object commitment sequence:

```text
caption -> o_1, o_2, ..., o_n
```

Each `o_i` is an object mention that the model has committed to as being visually present.

For POPE, each yes/no question is a horizon-one object commitment:

```text
question: Is there an object o in the image?
commitment: answer yes or no for o
```

The unified method estimates visual support for each object commitment using multiple evidence sources, then controls how much risk can be accumulated.

## 2. Notation

For image `I` and object claim `o`:

```text
L(I)          self-object ledger, model-generated visible object set
V(o)          claim verification yes-count on real image
V_cf(o)       claim verification yes-count on counterfactual blank image
K             number of claim verification votes
lift(o)       V(o) - V_cf(o)
r_clip(o)     CLIP grounding risk
s_det(o)      detector score, e.g. OWL-ViT max score
rank(o)       order of o in the caption object sequence, 0-indexed
spent         current wallet expenditure
alpha         total wallet budget
cost(o)       risk cost assigned to claim o
```

In `exp724_openvocab_wallet_rank2_thr3`, inherited from the successful `exp672` setting but with open-vocabulary claim extraction, the main CHAIR wallet parameters are:

```text
alpha = 1.10
K = 3
claim verification threshold = 2 / 3
reject threshold = 3 / 3
self-object ledger votes = 3
self-object ledger threshold = 2 / 3
missing cost = 0.38
ledger-supported cost = 0.05
vote-gap cost = 0.16
counterfactual lift-gap cost = 0.24
minimum lift = 1
late cost = 0.085
CLIP risk threshold = 0.755
CLIP risk scale = 7.0
reward = 0.12
decision start rank = 2
```

## 3. Full CHAIR Pipeline

The CHAIR-side algorithm has the following stages:

```text
1. Generate initial caption.
2. Extract open-vocabulary object claims from the caption.
3. Build a self-object ledger from model self-audit votes.
4. Verify each object claim using multi-vote visual claim verification.
5. Verify the same claims on a counterfactual blank image.
6. Compute CLIP grounding risk for each claim.
7. Optionally compute detector support and knockoff margins.
8. Sort claims by caption order.
9. Protect early object commitments.
10. From later claims onward, compute risk cost and spend wallet budget.
11. Reject claims whose projected risk exceeds the wallet.
12. Enforce rejected claims in the final caption.
```

The key design choice is that the wallet does not treat all claims independently. It controls the cumulative risk of the caption as a sequence.

## 4. Object Claim Extraction

### 4.1 Purpose

Object claim extraction converts a free-form caption into candidate visual commitments.

Example:

```text
Caption:
A man is riding a horse near a car, with a dog standing beside him.

Open-vocabulary claims:
man, horse, car, dog
```

The method-side claim is `man`, not `person`. This matters because `man -> person` is a COCO/CHAIR evaluation mapping and should not be used as inference-time prior knowledge.

### 4.2 Current Open-Vocabulary Extraction

The current extractor uses a lightweight text chunking heuristic:

```text
1. Lowercase the caption.
2. Split by punctuation and boundary words.
3. Remove determiners, quantifiers, pronouns, and generic non-object words.
4. Remove common leading visual modifiers, e.g. red, large, wooden.
5. Keep short noun-like chunks as object mentions.
6. Apply only generic plural normalization, e.g. glasses -> glass.
7. Deduplicate while preserving order.
```

Examples:

```text
A man is riding a horse near a car, with a dog standing beside him.
-> man, horse, car, dog

The scene features a corner view of a plaza with a large street sign positioned at a sharp angle.
-> street sign

Two men are sitting at a dining table with wine glasses and a white dog.
-> men, dining table, wine glass, dog
```

### 4.3 Why This Is Not Benchmark-Specific

The extractor no longer enumerates COCO/CHAIR categories to decide claims. It extracts what the caption says.

```text
Method side:
man, horse, car, dog

Evaluation side, CHAIR only:
man may be counted as person by the evaluator.
```

This separation prevents the method from being criticized as benchmark-specialized.

## 5. Self-Object Ledger

### 5.1 Purpose

The self-object ledger is a model-generated list of objects that the model independently believes are visible in the image.

It is not ground truth. It is not a detector. It is a weak positive visual prior produced by the same VLM through self-audit.

### 5.2 Computation

For each image, the model is asked several ledger prompts such as:

```text
List all visible concrete objects in this image as comma-separated nouns.
List only the concrete objects you are confident are actually visible in the image.
Name the directly visible objects in the image. Avoid guesses and scene-prior objects.
```

For `M` ledger votes:

```text
ledger_text_1, ..., ledger_text_M = VLM(I, ledger_prompt_m)
```

Each ledger output is parsed into open-vocabulary object mentions:

```text
L_m = extract_objects(ledger_text_m)
```

Each object receives a vote count:

```text
count_L(o) = sum_m 1[o in L_m]
```

Final ledger:

```text
L(I) = { o | count_L(o) >= tau_L }
```

For the current CHAIR wallet run:

```text
M = 3
tau_L = 2
```

So an object must appear in at least 2 of 3 ledger outputs.

### 5.3 Wallet Signal

For each claim `o`:

```text
ledger_supported(o) = o in L(I)
ledger_missing(o)   = o not in L(I), if L(I) is non-empty
```

This becomes a base cost:

```text
if ledger_supported(o): base_cost = ledger_cost
else:                   base_cost = missing_cost
```

Current CHAIR setting:

```text
ledger_cost = 0.05
missing_cost = 0.38
```

Interpretation:

```text
Claim in ledger     -> low base risk
Claim missing ledger -> higher base risk
```

## 6. Multi-Vote Claim Verification

### 6.1 Purpose

Claim verification asks the VLM to verify whether each extracted object claim is directly supported by the image.

It checks the model's caption against the image, instead of trusting the caption.

### 6.2 Prompt Structure

The prompt contains the object claims:

```text
Object claims to verify: man, horse, car, dog
```

Then it asks for per-object yes/no verdicts:

```text
For each object claim, answer whether that object is clearly visible in the image.
Say no when the object is only guessed, implied by context, occluded beyond recognition,
or not directly visible.
```

Several prompt templates are rotated to reduce template-specific artifacts.

### 6.3 Vote Collection

For `K` verification votes:

```text
raw_vote_k = VLM(I, verification_prompt_k)
```

The output is parsed into verdicts:

```text
o: yes / no
```

For each object:

```text
V(o)      = number of yes votes
N(o)      = number of no votes
```

Current setting:

```text
K = 3
accept threshold = 2
reject threshold = 3
```

Decision before wallet:

```text
if V(o) >= 2:
    claim_verdict(o) = True
elif N(o) >= 3:
    claim_verdict(o) = False
else:
    claim_verdict(o) = Unknown
```

Only claims with `claim_verdict(o) == True` enter the main wallet loop. Claims already rejected by verification are not charged into the wallet because they are already filtered out.

### 6.4 Wallet Signal: Vote Gap Cost

The vote gap measures how far a claim is from unanimous support.

```text
vote_gap(o) = K - V(o)
```

Current cost:

```text
vote_gap_cost(o) = vote_gap(o) * 0.16
```

Examples:

```text
V(o)=3 -> vote_gap=0 -> cost=0.00
V(o)=2 -> vote_gap=1 -> cost=0.16
V(o)=1 -> not accepted into wallet under 2/3 threshold
```

Interpretation:

```text
A 2/3 yes claim is accepted but still risky.
A 3/3 yes claim is stronger and pays less.
```

## 7. Counterfactual Verification and Lift

### 7.1 Purpose

Some yes judgments may come from language priors rather than visual evidence.

Example:

```text
Question: Is there a tie?
A person in formal clothing may trigger yes even when no tie is visible.
```

Counterfactual verification tests this by replacing the real image with a blank image and asking the same verification question.

### 7.2 Computation

For each verification prompt, the same text is evaluated with a zero image:

```text
raw_cf_vote_k = VLM(blank_image, verification_prompt_k)
```

Then:

```text
V_cf(o) = number of yes votes on blank image
```

Counterfactual lift:

```text
lift(o) = V(o) - V_cf(o)
```

If the object receives yes votes on the real image but also yes votes on the blank image, the lift is small.

Examples:

```text
Real image:  car yes yes yes -> V(car)=3
Blank image: car no  no  no  -> V_cf(car)=0
lift(car)=3

Real image:  tie yes yes no -> V(tie)=2
Blank image: tie yes yes no -> V_cf(tie)=2
lift(tie)=0
```

### 7.3 Wallet Signal: Lift Gap Cost

The wallet expects a minimum lift:

```text
min_lift = 1
```

Lift gap:

```text
lift_gap(o) = max(0, min_lift - lift(o))
```

Current cost:

```text
lift_gap_cost(o) = lift_gap(o) * 0.24
```

Examples:

```text
lift=3 -> cost=0
lift=1 -> cost=0
lift=0 -> cost=0.24
```

In `exp724`, counterfactual verification does not directly reject claims:

```text
CLAIM_COUNTERFACTUAL_REJECT=False
```

Instead, it contributes to the wallet cost.

## 8. CLIP Grounding Risk

### 8.1 Purpose

CLIP risk estimates whether an object phrase is grounded in the image using image-text similarity. It is a continuous score rather than a yes/no vote.

Lower risk means better grounding.

### 8.2 Image Features

For each image, CLIP features are built from:

```text
1. Full image.
2. Local grid crops, if local verification is enabled.
3. Center crop, if enabled.
```

For a 2x2 grid plus center crop:

```text
features = [full_image, crop_1, crop_2, crop_3, crop_4, center_crop]
```

### 8.3 Object Phrase Risk

For each object claim `o`, compute text grounding risk on each image feature:

```text
risk_j(o) = score_text_grounding_risk(feature_j, phrase=o, prompt="a photo of {}")
```

Then take the best local support:

```text
r_clip(o) = min_j risk_j(o)
```

The `min` is important: if an object is small but visible in a crop, that crop can rescue it.

### 8.4 Hard CLIP Veto

CLIP can also directly veto claims depending on threshold settings.

Current relevant thresholds:

```text
CLAIM_CLIP_VETO=True
CLAIM_CLIP_VETO_THRESHOLD=0.90
CLAIM_CLIP_VETO_LEDGER_MISSING_THRESHOLD=0.765
CLAIM_CLIP_VETO_LEDGER_SUPPORTED_THRESHOLD=0.80
CLAIM_CLIP_VETO_MODE=all
```

A claim can be rejected if:

```text
r_clip(o) >= adjusted_clip_threshold(o)
```

The adjusted threshold depends on ledger support, yes-count, lateness, and other switches.

In the current successful-style setup, ledger-missing claims are subject to a stricter threshold:

```text
if ledger_missing(o): threshold = min(threshold, 0.765)
```

Ledger-supported claims may receive a more permissive threshold:

```text
if ledger_supported(o) and yes_count sufficient:
    threshold = max(threshold, 0.80)
```

### 8.5 Wallet Signal: CLIP Risk Cost

Even if a claim is not directly vetoed, its CLIP risk is converted into a wallet cost:

```text
clip_cost(o) = max(0, r_clip(o) - clip_budget_threshold) * clip_cost_scale
```

Current setting:

```text
clip_budget_threshold = 0.755
clip_cost_scale = 7.0
```

Examples:

```text
r_clip=0.740 -> cost=0
r_clip=0.780 -> cost=(0.780 - 0.755) * 7.0 = 0.175
r_clip=0.820 -> cost=(0.820 - 0.755) * 7.0 = 0.455
```

Interpretation:

```text
High CLIP risk consumes wallet budget quickly.
```

## 9. Detector Evidence

### 9.1 Purpose

Detector evidence is optional. It uses OWL-ViT to estimate whether an object phrase has direct detector support.

### 9.2 Computation

For object phrase `o`, the detector is queried with prompts:

```text
a photo of a {o}
a photo of the {o}
{o}
```

OWL-ViT returns detection scores. The method stores:

```text
s_det(o) = max detection score over returned boxes
```

### 9.3 Use Cases

Detector scores can be used for:

```text
1. Hard detector veto: reject if score below threshold.
2. Detector rescue: rescue if score above threshold.
3. POPE detector-calibrated yes/no bias.
```

In current `exp724` CHAIR run:

```text
CLAIM_DETECTOR_RESCUE=False
CLAIM_DETECTOR_VETO=False
```

So detector scores are not part of the active CHAIR wallet cost.

In current POPE success-style run, detector calibration is active:

```text
YES_NO_BIAS_MODE=detector_calibrated_soft_overtrust_object_commitment_controller
OWLViT threshold = 0.15
OWLViT weight = 0.15
```

This means detector evidence helps calibrate the yes/no object commitment.

## 10. Knockoff Margin

### 10.1 Purpose

Knockoff margin checks whether the claimed object is visually distinguishable from similar alternative objects.

Example:

```text
claim: car
knockoffs: bicycle, motorcycle, airplane, bus, train, truck, boat
```

If CLIP believes a knockoff is more grounded than the claim, the claim is suspicious.

### 10.2 Computation

For claim `o` and knockoff set `K(o)`:

```text
r_clip(o)        = CLIP risk of claim
r_clip(k)        = CLIP risk of knockoff k
best_knockoff    = argmin_k r_clip(k)
margin(o)        = r_clip(best_knockoff) - r_clip(o)
```

Interpretation:

```text
margin > 0: claim is better grounded than its best knockoff.
margin < 0: a competing object is better grounded.
```

### 10.3 Wallet Signal

If knockoff budget cost is enabled:

```text
knockoff_cost(o) = max(0, margin_threshold - margin(o)) * knockoff_budget_cost
```

Current CHAIR `exp724` setting:

```text
CLAIM_KNOCKOFF_VETO=False
CLAIM_KNOCKOFF_BUDGET_COST=0.0
```

So knockoff is documented as an available evidence signal, but it is not active in the current CHAIR wallet run.

POPE has optional knockoff modes, but the current POPE rerun also has knockoff disabled.

## 11. Object Order and Late Commitment Risk

### 11.1 Purpose

In caption generation, later object mentions are often more hallucination-prone. Early mentions tend to be main visual content; later mentions may be scene-prior completions.

The method therefore treats a caption as a sequence:

```text
o_1, o_2, ..., o_n
```

### 11.2 Rank Computation

For each object claim, locate its first occurrence in the caption:

```text
rank(o) = order of first appearance among extracted claims
```

The code computes word offsets, then sorts claims by offset.

Example:

```text
Caption:
A man is riding a horse near a car, with a dog standing beside him.

rank 0: man
rank 1: horse
rank 2: car
rank 3: dog
```

### 11.3 Early Commitment Protection

The current strategy protects the first two object commitments:

```text
CLAIM_SEQ_BUDGET_DECISION_START_RANK=2
```

Since ranks are 0-indexed:

```text
rank 0 and rank 1 are decision-exempt.
```

For these claims:

```text
cost = 0
accepted = True
decision_exempt = True
```

The purpose is to protect main-object recall.

### 11.4 Late Cost

Starting at:

```text
CLAIM_SEQ_BUDGET_START_AFTER=2
```

late cost is:

```text
late_cost(o) = (rank(o) - start_after + 1) * late_cost_scale
```

Current setting:

```text
late_cost_scale = 0.085
```

Examples:

```text
rank=2 -> late cost = 0.085
rank=3 -> late cost = 0.170
rank=4 -> late cost = 0.255
```

This makes later unsupported claims progressively more expensive.

## 12. Risk Wallet Cost Formula

For each verified claim `o` after the protected prefix, the wallet cost is:

```text
cost(o) =
    base_ledger_cost(o)
  + vote_gap_cost(o)
  + lift_gap_cost(o)
  + clip_risk_cost(o)
  + knockoff_cost(o)
  + late_position_cost(o)
```

For the current CHAIR configuration, knockoff cost is disabled, so:

```text
cost(o) =
    [0.05 if o in L(I), else 0.38]
  + max(0, K - V(o)) * 0.16
  + max(0, 1 - lift(o)) * 0.24
  + max(0, r_clip(o) - 0.755) * 7.0
  + late_position_cost(o)
```

Where:

```text
K = 3
lift(o) = V(o) - V_cf(o)
late_position_cost(o) = max active only when rank(o) >= 2
```

## 13. Wallet Acceptance Rule

The wallet maintains cumulative expenditure:

```text
spent = 0
```

For each accepted-eligible claim in order:

```text
projected_spent = spent + cost(o)
```

Decision:

```text
if projected_spent <= alpha:
    accept o
    spent = projected_spent
else:
    reject o
```

Current budget:

```text
alpha = 1.10
```

### 13.1 Reward

If a claim is strongly supported, the method gives back some budget:

```text
if ledger_supported(o) and V(o) == K:
    spent = max(0, spent - reward)
```

Current setting:

```text
reward = 0.12
```

This prevents true late objects from being overly penalized when evidence is strong.

## 14. Worked Example

Suppose the extracted sequence is:

```text
rank 0: man
rank 1: horse
rank 2: car
rank 3: dog
rank 4: umbrella
```

Protected prefix:

```text
man   -> accepted, cost=0
horse -> accepted, cost=0
```

Now `car`:

```text
ledger_supported = True
V(car)=3
V_cf(car)=0
lift=3
r_clip=0.740
rank=2
```

Cost:

```text
base ledger cost = 0.05
vote gap cost    = (3 - 3) * 0.16 = 0
lift gap cost    = max(0, 1 - 3) * 0.24 = 0
clip cost        = max(0, 0.740 - 0.755) * 7.0 = 0
late cost        = (2 - 2 + 1) * 0.085 = 0.085

total cost       = 0.135
```

Accept:

```text
spent = 0.135
```

Reward applies because ledger-supported and 3/3 yes:

```text
spent = max(0, 0.135 - 0.12) = 0.015
```

Now `dog`:

```text
ledger_missing = True
V(dog)=2
V_cf(dog)=1
lift=1
r_clip=0.780
rank=3
```

Cost:

```text
missing cost  = 0.38
vote gap      = (3 - 2) * 0.16 = 0.16
lift gap      = max(0, 1 - 1) * 0.24 = 0
clip cost     = (0.780 - 0.755) * 7.0 = 0.175
late cost     = (3 - 2 + 1) * 0.085 = 0.170

total cost    = 0.885
```

Accept if:

```text
0.015 + 0.885 = 0.900 <= 1.10
```

Now `umbrella`:

```text
ledger_missing = True
V(umbrella)=2
V_cf(umbrella)=2
lift=0
r_clip=0.790
rank=4
```

Cost:

```text
missing cost  = 0.38
vote gap      = 0.16
lift gap      = 0.24
clip cost     = (0.790 - 0.755) * 7.0 = 0.245
late cost     = (4 - 2 + 1) * 0.085 = 0.255

total cost    = 1.28
```

Reject if current spent is already 0.900:

```text
0.900 + 1.28 > 1.10
```

So `umbrella` is rejected or locally constrained.

## 15. Rejection, Rescue, and Enforcement

### 15.1 Rejection

A claim may be rejected by several mechanisms:

```text
1. Verification hard no: no-count reaches reject threshold.
2. Counterfactual hard reject, if enabled.
3. CLIP hard veto.
4. Detector hard veto, if enabled.
5. Knockoff hard veto, if enabled.
6. Wallet budget overflow.
```

In current `exp724`, the main active rejectors are:

```text
verification hard no
CLIP hard veto
wallet budget overflow
```

Counterfactual contributes cost but does not directly reject.

### 15.2 Rescue

Some claims can be rescued if they are supported by auxiliary evidence.

Configured rescue sources include:

```text
self-object ledger rescue
low-risk ledger rescue
counterfactual lift rescue
detector rescue, if enabled
```

Current setting:

```text
CLAIM_RESCUE_SELF_LEDGER=True
CLAIM_RESCUE_LEDGER_LOWRISK=True
CLAIM_RESCUE_COUNTERFACTUAL_LIFT=True
CLAIM_RESCUE_SKIP_SEQ_REJECTED=True
```

Important: if a claim was rejected by the sequential wallet after the configured rank, rescue can be skipped. This gives the wallet final authority over late high-risk claims.

### 15.3 Enforcement

Once rejected claims are identified, final caption editing happens through enforcement.

Current setting:

```text
CLAIM_REWRITE_CAPTION=False
CLAIM_ENFORCE_FORBIDDEN=True
CLAIM_ENFORCE_MODE=local
```

So the method does not regenerate a new caption. Instead, it locally removes or weakens rejected object mentions.

If enforcement is disabled, the wallet only logs decisions and does not change the final caption. Therefore, enforcement is necessary for wallet decisions to affect CHAIR metrics.

## 16. POPE Horizon-One Version

POPE asks a single object-existence question:

```text
Is there a dog in the image?
```

So there is no long caption sequence and no multi-claim wallet in the current POPE success configuration. The analogous object commitment is horizon-one:

```text
o = queried object
commitment = answer yes or no for o
```

Current POPE success-style configuration:

```text
SELF_OBJECT_LEDGER=False
CLAIM_VERIFY_CAPTION=False
CLAIM_COUNTERFACTUAL_VERIFY=False
YES_NO_BIAS_MODE=detector_calibrated_soft_overtrust_object_commitment_controller
YES_NO_BIAS=140
YES_NO_CLIP_THRESHOLD=0.7725
YES_NO_MARGIN_TAU=1.2
YES_NO_MARGIN_TEMP=0.35
OBJECT_DEFERRAL_DELTA=2.0
OBJECT_DEFERRAL_TOPK=6
OBJECT_COMMITMENT_MAX_ABS_BIAS=2.0
```

### 16.1 POPE Evidence Signals

The current POPE controller mainly uses:

```text
1. Queried object phrase from the question.
2. CLIP/object-commitment risk during yes/no generation.
3. OWL-ViT detector score for the queried object.
4. Soft yes/no logit bias calibration.
```

OWL-ViT detector score:

```text
s_det(o) = max OWL-ViT score for prompts involving object o
```

This score is placed into runtime context:

```text
degf_yes_no_detector_score = s_det(o)
```

The decoding-time controller uses this evidence to calibrate yes/no bias. If object evidence is weak, it suppresses over-trusting yes. If evidence is strong, it avoids over-suppressing true positives.

### 16.2 Why POPE Is Faster

POPE currently does not run:

```text
self-object ledger
caption object extraction
multi-vote claim verification
counterfactual verification
caption enforcement
```

Each sample only generates a short yes/no answer with:

```text
max_new_tokens = 3
```

This is why POPE is much faster than CHAIR.

## 17. Unified Algorithm Pseudocode

### 17.1 CHAIR Sequential Wallet

```text
Input: image I, initial caption c
Output: revised caption c'

claims = ExtractOpenVocabularyObjectClaims(c)
ledger = BuildSelfObjectLedger(I)

for each claim o in claims:
    V[o], N[o] = MultiVoteVerify(I, o)
    V_cf[o] = MultiVoteVerify(blank_image, o)
    lift[o] = V[o] - V_cf[o]
    r_clip[o] = ComputeCLIPGroundingRisk(I, o)
    s_det[o] = OptionalDetectorScore(I, o)

verdict[o] = InitialVerificationDecision(V[o], N[o])
ordered_claims = SortByCaptionOffset(claims, c)

spent = 0
for rank, o in ordered_claims:
    if verdict[o] is not True:
        continue

    if rank < decision_start_rank:
        accept(o)
        continue

    cost = 0
    cost += ledger_cost if o in ledger else missing_cost
    cost += max(0, K - V[o]) * vote_gap_cost
    cost += max(0, min_lift - lift[o]) * lift_gap_cost
    cost += max(0, r_clip[o] - clip_threshold) * clip_cost_scale
    cost += LateCost(rank)

    if spent + cost <= alpha:
        accept(o)
        spent += cost
        if o in ledger and V[o] == K:
            spent = max(0, spent - reward)
    else:
        reject(o)

c' = EnforceRejectedClaims(c, rejected_claims)
return c'
```

### 17.2 POPE Horizon-One Controller

```text
Input: image I, question q about object o
Output: yes/no answer

o = ExtractQueriedObject(q)
s_det = DetectorScore(I, o)
r_clip = RuntimeObjectCommitmentRisk(I, o)

bias = CalibrateYesNoBias(
    base_bias,
    clip_risk=r_clip,
    detector_score=s_det,
    margin_tau,
    margin_temp,
    max_abs_bias,
)

answer = GenerateYesNo(I, q, bias=bias)
return answer
```

## 18. Logging Fields

The CHAIR log line `[Claim Verify]` contains most evidence needed for analysis:

```text
candidates          extracted object claims
verdicts            final claim verdicts
yes                 real-image verification yes counts
no                  real-image verification no counts
offsets             object mention positions in caption
cf_yes              blank-image yes counts
cf_no               blank-image no counts
cf_reject           counterfactual rejected claims, if hard reject enabled
late_unverified     late claims rejected for insufficient verification
clip_risks          CLIP risk per claim
clip_veto           CLIP-vetoed claims
detector_scores     detector scores per claim
detector_veto       detector-vetoed claims
knockoff            knockoff margins
knockoff_veto       knockoff-vetoed claims
seq_budget          wallet trace per claim
seq_reject          wallet-rejected claims
rescue              rescued claims
```

The wallet trace records:

```text
rank
ledger
yes
cf_yes
lift
clip_risk
cost
spent_before
spent_after
accepted
decision_exempt
```

This makes it possible to audit why each claim was accepted or rejected.

## 19. Current Method Claim

The method can be summarized as:

```text
Evidence-Calibrated Object Commitment Control estimates whether each object commitment is visually supported using self-audit, verification votes, counterfactual lift, CLIP grounding risk, detector evidence, and sequence position. In caption generation, these signals are converted into a cumulative risk wallet that protects early main-object commitments while constraining unsupported later commitments. In yes/no evaluation, the same evidence principle becomes a horizon-one object commitment controller.
```

## 20. Important Caveats and Next Improvements

1. Open-vocabulary extraction is cleaner than COCO extraction, but it is heuristic and may extract non-object noun phrases. The current filters remove many obvious artifacts, but a stronger noun-phrase parser could improve precision.
2. The self-object ledger is model-generated evidence, not ground truth. It should be described as weak positive evidence rather than a trusted oracle.
3. The CHAIR high-performance wallet is expensive because it performs multiple extra VLM generations.
4. The current POPE success run does not use self-object ledger or claim verification, so it is much faster than CHAIR.
5. A future efficiency version should use risk-triggered evidence collection: only run verification/counterfactual checks for high-risk or late claims.
