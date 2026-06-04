# 本周科研进展报告（2026-06-02）

## 1. 本周核心目标

本周的核心目标是把 CHAIR 侧和 POPE 侧已经有效的两个方法统一成一个完整方法，而不是分别讲成两个 benchmark-specific trick。

当前两个成功点是：

- CHAIR 侧：`exp672_late_only_wallet_rank2_thr3`，在 120-sample CHAIR 上四项指标均超过 CoFi baseline。
- POPE 侧：`pope_seqrisk_horizon1_confirm_20260531`，在 POPE random / popular / adversarial 三个 split 上均超过 CoFi baseline。

二者可以统一为一个方法：**Evidence-Calibrated Object Commitment Control**。核心观点是：

> 多模态幻觉本质上是模型在视觉证据不足时做出了过强的 object commitment。CHAIR 是多步 object commitment 序列，POPE 是 horizon-one queried-object commitment。二者可以用同一套视觉证据校准和风险控制机制处理。

## 2. 统一方法：Evidence-Calibrated Object Commitment Control

### 2.1 问题定义

给定图像 `I` 和模型即将声明的物体 `o`，我们把“模型声称物体 `o` 存在”称为一次 **object commitment**。

在 CHAIR 中，一个 caption 通常包含多个 object commitments：

```text
c_1, c_2, ..., c_t, ...
```

例如模型先说 `person`，再说 `bench`，后面又补充 `backpack`、`handbag` 等。越往后，物体声明越容易受到语言先验和场景共现驱动，从而产生 hallucinated object。

在 POPE 中，每个问题只询问一个目标物体是否存在，例如：

```text
Is there a bicycle in the image?
```

这可以看作长度为 1 的 object commitment：模型只需要决定是否接受 queried object `o_q` 的存在声明。因此 POPE 是 CHAIR sequential commitment 的 horizon-one 特例。

统一目标是：对每个 object commitment 计算视觉证据和风险成本，并决定是否接受该 commitment。

### 2.2 核心思想

方法不直接惩罚所有 noun，也不简单把模型推向更短 caption 或更多 No。它对每个物体声明做一个 evidence-calibrated decision：

```text
Accept / Reject / Weaken object commitment
```

其中：

- `Accept`：视觉证据足够，允许模型保留该物体声明。
- `Reject`：视觉证据不足且风险成本过高，阻止该物体声明进入最终输出。
- `Weaken`：在 yes/no 场景下，降低模型回答 yes 的倾向；在 caption 场景下，对低证据后续物体施加预算约束或后处理约束。

该方法的关键不是“让模型少说”，而是“让模型只在视觉证据足够时承诺一个具体物体存在”。

## 3. 具体算法内容

### 3.1 输入与输出

算法输入：

- 图像 `I`
- 候选物体声明 `o`
- 当前生成上下文 `x`
- 物体顺序 `rank(o)`，即该物体是 caption 中第几个 object commitment
- 多个视觉/语言证据信号

算法输出：

- `accept(o) ∈ {true, false}`
- 对 CHAIR：是否保留、删除或约束该 object claim
- 对 POPE：是否降低 yes commitment，最终影响 yes/no 答案

### 3.2 证据信号

当前实验中已经使用或可统一使用的证据信号包括：

| 信号 | 含义 | 在 CHAIR 中的作用 | 在 POPE 中的作用 |
|---|---|---|---|
| object order | 当前物体是第几个被声明的物体 | 后续物体风险更高 | horizon-one，默认 rank=1 |
| self-object ledger | 模型自检图中有哪些物体 | ledger 支持的物体成本更低 | 可作为 queried object 的弱视觉支持 |
| claim verification vote | 多轮视觉问答/验证是否支持该物体 | yes vote 越少，风险越高 | yes/no answer 的视觉校准信号 |
| counterfactual lift | 与反事实/空白验证相比，真实图像是否更支持该物体 | lift 不足说明可能是语言先验 | 抑制 popular/adversarial false positive |
| CLIP / detector evidence | 图像和物体文本的视觉匹配或检测证据 | 低证据 object claim 成本更高 | queried object 证据不足时降低 yes |
| late cost | 后续物体声明的额外风险 | 防止长 caption 后段漂移 | POPE 中通常为 0 或常数 |

### 3.3 风险钱包

对每个 object commitment `o`，算法计算一个风险成本：

```text
cost(o) = base_cost(o)
        + vote_gap_cost(o)
        + counterfactual_lift_cost(o)
        + visual_evidence_cost(o)
        + order_cost(o)
```

其中：

```text
base_cost(o) = ledger_cost          if o is supported by object ledger
             = missing_cost         otherwise
```

```text
vote_gap_cost(o) = max(0, required_votes - yes_votes(o)) * vote_gap_weight
```

```text
counterfactual_lift_cost(o) = max(0, min_lift - lift(o)) * lift_gap_weight
```

```text
visual_evidence_cost(o) = max(0, visual_risk(o) - threshold) * visual_cost_weight
```

```text
order_cost(o) = max(0, rank(o) - start_rank + 1) * late_cost
```

然后维护一个风险预算 `B`：

```text
spent = 0
for each object commitment o_t:
    if rank(o_t) is protected:
        accept(o_t)
        continue

    projected = spent + cost(o_t)
    if projected <= B:
        accept(o_t)
        spent = projected
        if o_t has strong visual support:
            spent = max(0, spent - reward)
    else:
        reject(o_t)
```

这个机制叫 risk wallet，因为 caption 中后续 object claims 会消耗预算；视觉证据强的物体可以低成本通过，甚至返还部分预算；视觉证据弱、vote 不足、counterfactual lift 不足的物体会更快耗尽预算并被拒绝。

## 4. CHAIR 侧实例：Sequential Risk Wallet

代表实验：`exp672_late_only_wallet_rank2_thr3`

### 4.1 具体策略

在 CHAIR 中，caption 是一个 object commitment 序列。`exp672` 的策略是：

1. 生成初始 caption。
2. 从 caption 中抽取 COCO object claims。
3. 对每个 object claim 做 claim verification。
4. 保护前两个 object commitments，不对其施加强约束。
5. 从第 3 个 object commitment 开始启用 risk wallet。
6. 如果后续 object claim 的证据不足且风险成本超过预算，则拒绝或约束该 claim。

对应关键配置：

```text
CLAIM_SEQ_BUDGET=True
CLAIM_SEQ_BUDGET_ALPHA=1.10
CLAIM_SEQ_BUDGET_DECISION_START_RANK=2
CLAIM_SEQ_BUDGET_START_AFTER=2
CLAIM_SEQ_BUDGET_MISSING_COST=0.38
CLAIM_SEQ_BUDGET_LEDGER_COST=0.05
CLAIM_SEQ_BUDGET_VOTE_GAP_COST=0.16
CLAIM_SEQ_BUDGET_LIFT_GAP_COST=0.24
CLAIM_SEQ_BUDGET_LATE_COST=0.085
CLAIM_SEQ_BUDGET_CLIP_COST=7.0
CLAIM_SEQ_BUDGET_CLIP_THRESHOLD=0.755
CLAIM_REJECT_VOTE_THRESHOLD=3
```

### 4.2 为什么保护前两个物体

实验观察表明，caption 中早期 object commitments 往往更贴近图像主体，后续 object commitments 更容易来自语言补全和场景共现。因此，如果从第一个或第二个物体就强行门控，容易误伤真实物体，导致 Recall 下降。

`exp672` 的 late-only rank-2 wallet 选择保护前两个 object commitments，只对后续物体加强 evidence control。这使方法能在降低 hallucination 的同时保持 Recall 和 Length。

## 5. POPE 侧实例：Horizon-One Commitment Controller

代表实验：`pope_seqrisk_horizon1_confirm_20260531`

### 5.1 具体策略

POPE 中每个问题只有一个 queried object，因此可视作 horizon-one commitment：

```text
commit(o_q) = answer yes to “Is there o_q in the image?”
```

方法不直接相信模型 yes/no logit，而是用视觉证据校准 yes commitment：

1. 读取 queried object `o_q`。
2. 计算图像对 `o_q` 的视觉证据，包括 CLIP / detector / overtrust calibration 信号。
3. 判断模型是否处在“语言先验倾向 yes，但视觉证据不足”的状态。
4. 如果是，则降低 yes commitment 的 logit 或置信度。
5. 输出校准后的 yes/no 答案。

对应关键配置：

```text
YES_NO_BIAS=140
YES_NO_CLIP_THRESHOLD=0.7725
YES_NO_BIAS_MODE=detector_calibrated_soft_overtrust_object_commitment_controller
YES_NO_MARGIN_TAU=1.2
YES_NO_MARGIN_TEMP=0.35
OBJECT_DEFERRAL_DELTA=2.0
OBJECT_DEFERRAL_TOPK=6
OBJECT_COMMITMENT_MAX_ABS_BIAS=2.0
```

### 5.2 为什么 POPE 是 horizon-one 特例

在 CHAIR 中，算法要处理多个 sequential object commitments；在 POPE 中，算法只处理一个 queried object commitment。因此可以把 POPE 写成同一个方法在 `T=1` 时的形式：

```text
CHAIR:  for t = 1 ... T, control commit(o_t)
POPE:   T = 1, control commit(o_q)
```

popular 和 adversarial split 中的错误尤其符合这个解释：目标物体通常与图像场景语义相关，语言先验倾向回答 yes，但视觉证据不足。因此 POPE 的主要问题就是 overtrusted horizon-one object commitment。

## 6. 统一算法伪代码

```text
Algorithm: Evidence-Calibrated Object Commitment Control

Input:
    image I
    task type task ∈ {CHAIR, POPE}
    generated caption draft y or queried object q
    budget B
    protected_rank K

If task == CHAIR:
    objects = extract_object_claims(y)
Else if task == POPE:
    objects = [q]

spent = 0
accepted = []
rejected = []

For each object o_t in objects:
    evidence = collect_visual_evidence(I, o_t)
    ledger_support = check_object_ledger(I, o_t)
    vote_score = claim_verify(I, o_t)
    cf_lift = counterfactual_lift(I, o_t)
    visual_risk = compute_visual_risk(I, o_t)

    If task == CHAIR and rank(o_t) < K:
        accepted.append(o_t)
        continue

    cost = compute_commitment_cost(
        ledger_support,
        vote_score,
        cf_lift,
        visual_risk,
        rank(o_t)
    )

    If spent + cost <= B:
        accepted.append(o_t)
        spent = spent + cost
        If evidence is strong:
            spent = max(0, spent - reward)
    Else:
        rejected.append(o_t)

If task == CHAIR:
    return caption constrained to accepted object claims
Else if task == POPE:
    return yes if queried object is accepted else no / weakened yes
```

## 7. 指标对比

这里以 CoFi 作为 baseline，因为它是当前日志中最稳定、最完整的参考线。

### 7.1 CHAIR 侧

| 方法 / 实验 | CHAIRs ↓ | CHAIRi ↓ | Recall ↑ | Length ↑ | 结论 |
|---|---:|---:|---:|---:|---|
| CoFi baseline | 18.1 | 6.1 | 65.2 | 55.7 | baseline |
| `exp672_late_only_wallet_rank2_thr3` | 16.667 | 5.838 | 66.240 | 68.292 | 四项均超过 baseline |
| 相对提升 | -1.433 | -0.262 | +1.040 | +12.592 | 幻觉更低，覆盖率和长度更高 |

### 7.2 POPE 侧

| 方法 / 实验 | Random Acc ↑ | Popular Acc ↑ | Adversarial Acc ↑ | 结论 |
|---|---:|---:|---:|---|
| CoFi baseline | 90.33 | 87.67 | 81.67 | baseline |
| `pope_seqrisk_horizon1_confirm_20260531` | 91.73 | 89.00 | 83.70 | 三个 split 均超过 baseline |
| 相对提升 | +1.40 | +1.33 | +2.03 | popular/adversarial 提升明显 |

补充：POPE 侧三个 split 的 Recall 均为 `87.13`，说明方法不是简单偏向回答 No，而是在减少 false positive 的同时保留了较高 yes recall。

## 8. 当前结论

这两个方法可以统一成一个方法：**Evidence-Calibrated Object Commitment Control**。

- CHAIR 是 sequential case：模型连续做出多个 object commitments，需要 risk wallet 控制后续 unsupported object claims。
- POPE 是 horizon-one case：模型只对 queried object 做一次 yes/no commitment，需要视觉证据校准来抑制 overtrusted yes。
- 两者共用同一个核心原则：不让语言先验单独决定物体存在，必须由视觉证据支持 object commitment。

当前证据表明，该统一思想在两个 benchmark 上都已经有正向结果：CHAIR 侧 `exp672` 四项超过 baseline，POPE 侧 `pope_seqrisk_horizon1_confirm` 三 split 超过 baseline。

## 9. 下周任务

1. **补 CHAIR full-500 验证**

   当前 `exp672` 是 120-sample 成功结果，下周需要做 full-500 稳定性验证，确认该方法不是前缀偶然过线。

2. **做同一算法的 CHAIR/POPE 统一实现**

   将 CHAIR sequential wallet 和 POPE horizon-one controller 整理到同一个算法接口中，共享 evidence features、risk cost 和 commitment decision 逻辑。

3. **减少 benchmark-specific 参数**

   当前 CHAIR 和 POPE 的参数仍不完全一致。下周要尝试把二者写成同一组参数族，最多只允许 horizon 或任务形态带来的自然差异。

4. **做机制诊断**

   对 CHAIR 中被拒绝的后续 object claims 和 POPE 中被纠正的 yes false positives 做统计，分析它们的视觉证据、counterfactual lift、object order、是否属于 common co-occurrence prior。

5. **修复语言 artifact 风险**

   后续实验发现 hard local enforcement 可能产生 `visible area` 这类文本污染。下周需要优先验证 sentence-level enforcement 或更自然的 constrained rewrite，避免指标提升来自不自然文本替换。

6. **准备组会/论文叙事**

   把方法叙事固定为：object hallucination is unsupported visual object commitment；CHAIR is sequential commitment, POPE is horizon-one commitment。组会报告重点展示统一算法、两侧指标对比和 full-500 验证计划。

## 10. 主要依据文件

- `logs/auto_iter/exp672_late_only_wallet_rank2_thr3_20260601_012110/summary.json`
- `logs/auto_iter/exp672_late_only_wallet_rank2_thr3_20260601_012110/run.info`
- `logs/auto_iter/pope_seqrisk_horizon1_confirm_20260531_20260531_214546/summary.json`
- `logs/auto_iter/pope_seqrisk_horizon1_confirm_20260531_20260531_214546/run.info`
- `docs/experiment_iteration_log.md`
