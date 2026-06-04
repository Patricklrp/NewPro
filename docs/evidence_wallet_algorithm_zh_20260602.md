# Evidence Wallet 多元证据收集与 Sequential Risk Wallet 算法说明

日期：2026-06-02

本文档整理当前方法中“多元证据收集”和“risk wallet 风险记账”的完整算法流程。重点说明每一个 risk 指标如何得到、代表什么含义、如何转化为 wallet cost，以及最终如何影响 object claim 的接受、拒绝和约束。

当前方法侧已经移除 COCO/CHAIR 词表映射：推理阶段抽取的是 open-vocabulary object mentions。COCO/CHAIR 映射只属于 CHAIR evaluator 的评测后处理，不再作为方法侧 object claim extraction 的先验。

## 1. 总体思想

我们把多模态幻觉看成：

```text
unsupported visual object commitment
```

也就是说，模型在 caption 或 yes/no answer 中对某个物体的存在做了承诺，但这个承诺没有足够视觉证据支持。

在 CHAIR 中，caption 是一个按顺序展开的 object commitment 序列：

```text
caption -> o_1, o_2, ..., o_n
```

其中每个 `o_i` 是 caption 中出现的一个 object mention，例如：

```text
A man is riding a horse near a car, with a dog beside him.

object commitment sequence:
man -> horse -> car -> dog
```

在 POPE 中，每个样本是一个 horizon-one object commitment：

```text
Question: Is there a dog in the image?
Object commitment: dog 是否存在
```

所以统一来看：

```text
CHAIR: 多个 object commitment 的序列控制
POPE: 单个 object commitment 的 yes/no 控制
```

核心算法是：

```text
对每个 object commitment 收集多源视觉证据；
把证据不足转化为 risk cost；
用 wallet 控制整个 caption 或当前 yes/no commitment 的风险。
```

## 2. 变量记号

对图像 `I` 和 object claim `o`，定义：

```text
L(I)        self-object ledger，即模型自审得到的可见物体集合
V(o)        real image 上 claim verification 的 yes 票数
N(o)        real image 上 claim verification 的 no 票数
V_cf(o)     counterfactual blank image 上的 yes 票数
N_cf(o)     counterfactual blank image 上的 no 票数
K           claim verification 总投票数
lift(o)     counterfactual lift，等于 V(o) - V_cf(o)
r_clip(o)   CLIP grounding risk，越高表示越不可靠
s_det(o)    detector score，例如 OWL-ViT 最大检测分数
rank(o)     object claim 在 caption 序列中的顺序，0-indexed
spent       当前 wallet 已花费风险预算
alpha       wallet 总预算
cost(o)     object claim o 的风险成本
```

当前 `exp724_openvocab_wallet_rank2_thr3` 的 CHAIR wallet 主参数继承自成功的 `exp672`，但 object extraction 已改成 open-vocabulary：

```text
alpha = 1.10
K = 3
claim verification accept threshold = 2 / 3
claim verification reject threshold = 3 / 3
self-object ledger votes = 3
self-object ledger threshold = 2 / 3
missing cost = 0.38
ledger-supported cost = 0.05
vote-gap cost = 0.16
counterfactual lift-gap cost = 0.24
minimum lift = 1
late cost = 0.085
CLIP budget threshold = 0.755
CLIP budget scale = 7.0
reward = 0.12
decision start rank = 2
```

## 3. CHAIR 侧完整流程

CHAIR 侧流程如下：

```text
1. 生成初始 caption。
2. 从 caption 中抽取 open-vocabulary object claims。
3. 用 self-object ledger 收集模型自审物体证据。
4. 对每个 object claim 做 multi-vote claim verification。
5. 对同一批 object claims 做 counterfactual blank-image verification。
6. 对每个 object claim 计算 CLIP grounding risk。
7. 可选计算 detector score 和 knockoff margin。
8. 按 object mention 在 caption 中出现的位置排序。
9. 保护前两个 object commitments。
10. 从第三个 object commitment 开始计算 risk cost。
11. 用 wallet 判断 accept / reject。
12. 对 rejected claims 做 caption enforcement。
```

它不是简单的“证据不足就删”，而是：

```text
允许 caption 有一定风险，但总风险预算有限；
越靠后的 object commitment 越需要更强证据；
多个弱证据会叠加成高成本；
当累计成本超过 wallet，就拒绝或约束该 object claim。
```

## 4. Open-Vocabulary Object Claim Extraction

### 4.1 目的

这一步把自然语言 caption 转成 object-level visual commitments。

例如：

```text
Caption:
A man is riding a horse near a car, with a dog standing beside him.

Object claims:
man, horse, car, dog
```

注意：当前方法侧不再把 `man` 映射成 `person`。

```text
方法侧 claim: man
评测侧 CHAIR mapping: man 可能由 evaluator 计入 person 类别
```

这个区分很重要，因为 `man -> person` 是 benchmark evaluator 的类别归一化，不应该进入方法的推理阶段。

### 4.2 当前抽取算法

当前实现使用一个轻量 open-vocabulary chunker：

```text
输入：caption 文本
输出：按出现顺序排列的 object mention list
```

步骤：

```text
1. caption 小写化。
2. 用标点和边界词切分短语。
3. 删除冠词、量词、代词和泛化词。
4. 删除常见视觉修饰词，如 red, large, wooden。
5. 丢弃明显不是物体的 head，如 scene, image, view, angle。
6. 对普通复数做轻量归一，如 glasses -> glass。
7. 按出现顺序去重。
8. 最多保留 max_objects 个 claims。
```

示例：

```text
A man is riding a horse near a car, with a dog standing beside him.
-> man, horse, car, dog

The scene features a corner view of a plaza with a large street sign positioned at a sharp angle.
-> street sign

Two men are sitting at a dining table with wine glasses and a white dog.
-> men, dining table, wine glass, dog
```

### 4.3 为什么这避免 Benchmark 特化

旧路径：

```text
caption -> COCO/CHAIR synonym table -> canonical COCO objects
```

新路径：

```text
caption -> open-vocabulary object mentions
```

因此模型推理时并不知道 COCO 类别集合，也不靠 CHAIR synonym table 决定检查哪些 object claims。

## 5. Self-Object Ledger

### 5.1 目的

Self-object ledger 是模型对图像进行自审后得到的一张“我认为图中可见物体”的清单。

它不是：

```text
不是 GT
不是 detector
不是 COCO annotation
```

它是：

```text
同一个 VLM 对图像进行独立物体盘点后得到的弱正视觉证据。
```

### 5.2 生成方式

模型会被额外问若干 ledger prompts，例如：

```text
List all visible concrete objects in this image as comma-separated nouns.
List only the concrete objects you are confident are actually visible in the image.
Name the directly visible objects in the image. Avoid guesses and scene-prior objects.
```

对同一张图生成 `M` 次：

```text
ledger_text_1, ..., ledger_text_M = VLM(I, ledger_prompt_m)
```

然后每个 ledger output 走 open-vocabulary extraction：

```text
L_m = ExtractObjects(ledger_text_m)
```

统计每个 object 出现次数：

```text
count_L(o) = sum_m 1[o in L_m]
```

最终 ledger：

```text
L(I) = { o | count_L(o) >= tau_L }
```

当前配置：

```text
M = 3
tau_L = 2
```

也就是一个物体至少在 3 次 ledger 生成中出现 2 次，才进入最终 ledger。

### 5.3 Ledger 如何进入 Risk Wallet

对每个 object claim `o`：

```text
ledger_supported(o) = o in L(I)
ledger_missing(o)   = o not in L(I), if L(I) is non-empty
```

基础成本：

```text
if ledger_supported(o):
    base_cost = ledger_cost
else:
    base_cost = missing_cost
```

当前配置：

```text
ledger_cost = 0.05
missing_cost = 0.38
```

直觉：

```text
ledger 中出现过的 claim，模型自审也支持，基础风险较低；
ledger 中没出现的 claim，缺少自审支持，基础风险较高。
```

## 6. Multi-Vote Claim Verification

### 6.1 目的

Claim verification 是对 caption 中 object claim 的显式视觉验证。

它问的是：

```text
caption 里提到的这些物体，图像里真的清楚可见吗？
```

### 6.2 Prompt 内容

输入包含 object claims：

```text
Object claims to verify: man, horse, car, dog
```

然后要求模型逐个回答 yes/no：

```text
For each object claim, answer whether that object is clearly visible in the image.
Say no when the object is only guessed, implied by context, occluded beyond recognition,
or not directly visible.
```

当前会轮换多个 verification templates，降低单一模板带来的偶然性。

### 6.3 投票计算

对每个 object claim，做 `K` 次验证：

```text
raw_vote_k = VLM(I, verification_prompt_k)
```

解析出：

```text
o: yes / no
```

统计：

```text
V(o) = yes votes on real image
N(o) = no votes on real image
```

当前配置：

```text
K = 3
accept threshold = 2
reject threshold = 3
```

初步 verdict：

```text
if V(o) >= 2:
    claim_verdict(o) = True
elif N(o) >= 3:
    claim_verdict(o) = False
else:
    claim_verdict(o) = Unknown
```

只有 `claim_verdict(o) == True` 的 claim 会进入 wallet 主循环。已经被 verification 判 False 的 claim 不再消耗 wallet，因为它已经被过滤。

### 6.4 Vote Gap Cost

Vote gap 表示 claim 离全票支持还差多少：

```text
vote_gap(o) = K - V(o)
```

转成 wallet cost：

```text
vote_gap_cost(o) = vote_gap(o) * lambda_vote
```

当前：

```text
lambda_vote = 0.16
```

例子：

```text
V(o)=3 -> vote_gap=0 -> cost=0
V(o)=2 -> vote_gap=1 -> cost=0.16
```

直觉：

```text
2/3 yes 可以接受，但不如 3/3 yes 稳，因此需要付一点风险成本。
```

## 7. Counterfactual Verification 与 Lift

### 7.1 目的

有些 object 的 yes 可能来自语言先验，而不是图像证据。

例如：

```text
person -> tie
kitchen -> oven
street -> car
```

模型可能因为场景先验而回答 yes。

Counterfactual verification 通过 blank image 测试这个问题。

### 7.2 计算方式

对同样的 verification prompt，把真实图像换成 blank / zero image：

```text
raw_cf_vote_k = VLM(blank_image, verification_prompt_k)
```

统计：

```text
V_cf(o) = yes votes on blank image
N_cf(o) = no votes on blank image
```

定义 counterfactual lift：

```text
lift(o) = V(o) - V_cf(o)
```

例子 1：强视觉证据

```text
Real image:  car yes yes yes -> V(car)=3
Blank image: car no  no  no  -> V_cf(car)=0
lift(car)=3
```

例子 2：语言先验强

```text
Real image:  tie yes yes no -> V(tie)=2
Blank image: tie yes yes no -> V_cf(tie)=2
lift(tie)=0
```

### 7.3 Lift Gap Cost

当前要求最小 lift：

```text
min_lift = 1
```

lift gap：

```text
lift_gap(o) = max(0, min_lift - lift(o))
```

转为 cost：

```text
lift_gap_cost(o) = lift_gap(o) * lambda_lift
```

当前：

```text
lambda_lift = 0.24
```

例子：

```text
lift=3 -> cost=0
lift=1 -> cost=0
lift=0 -> cost=0.24
```

当前配置中：

```text
CLAIM_COUNTERFACTUAL_REJECT=False
```

所以 counterfactual 不直接拒绝 claim，而是通过 lift gap 增加 wallet cost。

## 8. CLIP Grounding Risk

### 8.1 目的

CLIP risk 是连续型视觉 grounding 证据。它衡量 object phrase 和图像是否匹配。

约定：

```text
r_clip(o) 越低，说明 object o 越像被图像支持；
r_clip(o) 越高，说明 grounding 越弱，风险越高。
```

### 8.2 图像特征构造

对图像构造 CLIP image features：

```text
1. full image
2. local grid crops，如果开启 local verify
3. center crop，如果开启 include center
```

例如 2x2 grid + center：

```text
features = [full, crop_1, crop_2, crop_3, crop_4, center]
```

### 8.3 Object Phrase Risk

对每个 object claim `o`，计算它和每个 image feature 的风险：

```text
risk_j(o) = score_text_grounding_risk(feature_j, phrase=o, prompt="a photo of {}")
```

最终取最小值：

```text
r_clip(o) = min_j risk_j(o)
```

为什么取 min？

```text
如果物体只在局部 crop 中明显可见，局部 crop 可以提供更强支持。
```

### 8.4 CLIP Hard Veto

CLIP 可以直接拒绝 claim：

```text
if r_clip(o) >= adjusted_threshold(o):
    reject o
```

当前相关配置：

```text
CLAIM_CLIP_VETO=True
CLAIM_CLIP_VETO_THRESHOLD=0.90
CLAIM_CLIP_VETO_LEDGER_MISSING_THRESHOLD=0.765
CLAIM_CLIP_VETO_LEDGER_SUPPORTED_THRESHOLD=0.80
CLAIM_CLIP_VETO_MODE=all
```

阈值会根据 ledger 情况调整：

```text
if ledger_missing(o):
    threshold = min(threshold, 0.765)

if ledger_supported(o) and yes_count sufficient:
    threshold = max(threshold, 0.80)
```

直觉：

```text
ledger missing 的 claim 更可疑，因此 CLIP 阈值更严格；
ledger supported 的 claim 更可信，因此阈值可以稍微放宽。
```

### 8.5 CLIP Wallet Cost

即使没有 hard veto，CLIP risk 也会进入 wallet：

```text
clip_cost(o) = max(0, r_clip(o) - tau_clip) * lambda_clip
```

当前：

```text
tau_clip = 0.755
lambda_clip = 7.0
```

例子：

```text
r_clip=0.740 -> clip_cost=0
r_clip=0.780 -> clip_cost=(0.780 - 0.755) * 7.0 = 0.175
r_clip=0.820 -> clip_cost=(0.820 - 0.755) * 7.0 = 0.455
```

直觉：

```text
CLIP 风险越高，wallet 消耗越快。
```

## 9. Detector Evidence

### 9.1 目的

Detector evidence 是可选视觉证据，用 OWL-ViT 判断 object phrase 是否能被检测到。

### 9.2 计算方式

对 object phrase `o`，使用以下文本 prompt：

```text
a photo of a {o}
a photo of the {o}
{o}
```

OWL-ViT 返回 boxes 和 scores，取最高分：

```text
s_det(o) = max detection score
```

### 9.3 用途

Detector score 可以用于：

```text
1. detector hard veto：分数过低则拒绝 claim
2. detector rescue：分数足够高则救回 claim
3. POPE yes/no bias calibration：校准 yes/no 倾向
```

当前 CHAIR `exp724` 中：

```text
CLAIM_DETECTOR_RESCUE=False
CLAIM_DETECTOR_VETO=False
```

所以 detector 不进入当前 CHAIR wallet cost。

当前 POPE 成功配置中，detector calibration 是 active 的：

```text
YES_NO_BIAS_MODE=detector_calibrated_soft_overtrust_object_commitment_controller
OWLViT threshold = 0.15
OWLViT weight = 0.15
```

## 10. Knockoff Margin

### 10.1 目的

Knockoff margin 检查 claim 和相似替代物之间的可区分性。

例如：

```text
claim: car
knockoffs: bicycle, motorcycle, airplane, bus, train, truck, boat
```

如果 CLIP 认为 `bus` 比 `car` 更像图像，那么 `car` 的 object commitment 就有风险。

### 10.2 计算方式

对 claim `o` 及其 knockoff set `K(o)`：

```text
r_clip(o) = claim risk
r_clip(k) = knockoff k risk
best_knockoff = argmin_k r_clip(k)
margin(o) = r_clip(best_knockoff) - r_clip(o)
```

解释：

```text
margin > 0: claim 比最佳替代物更受图像支持
margin < 0: 某个替代物比 claim 更受图像支持
```

### 10.3 Wallet Cost

如果开启 knockoff budget cost：

```text
knockoff_cost(o) = max(0, margin_threshold - margin(o)) * lambda_knockoff
```

当前 CHAIR `exp724`：

```text
CLAIM_KNOCKOFF_VETO=False
CLAIM_KNOCKOFF_BUDGET_COST=0.0
```

因此 knockoff 是可用证据项，但当前 wallet 主实验中没有启用。

## 11. Object Order 与 Late Commitment Risk

### 11.1 目的

Caption 中越靠后的 object mention，越可能来自语言补全或场景先验。

因此我们把 caption 看成：

```text
o_1, o_2, ..., o_n
```

并给后续 object commitments 增加位置风险。

### 11.2 Rank 计算

对每个 object claim，在 caption 中找到首次出现位置，然后排序：

```text
rank(o) = object claim 在 caption 中首次出现的顺序
```

例子：

```text
Caption:
A man is riding a horse near a car, with a dog beside him.

rank 0: man
rank 1: horse
rank 2: car
rank 3: dog
```

### 11.3 保护前两个 Object Commitments

当前配置：

```text
CLAIM_SEQ_BUDGET_DECISION_START_RANK=2
```

由于 rank 从 0 开始：

```text
rank 0 和 rank 1 不参与强 wallet 拒绝。
```

对于这两个 claim：

```text
cost = 0
accepted = True
decision_exempt = True
```

动机：

```text
前两个 object 往往是主视觉内容；
过早强约束容易伤害 recall；
所以先保护主物体，再控制后续高风险细节。
```

### 11.4 Late Cost

从以下 rank 开始增加 late cost：

```text
CLAIM_SEQ_BUDGET_START_AFTER=2
```

公式：

```text
late_cost(o) = (rank(o) - start_after + 1) * lambda_late
```

当前：

```text
lambda_late = 0.085
```

例子：

```text
rank=2 -> late_cost = 0.085
rank=3 -> late_cost = 0.170
rank=4 -> late_cost = 0.255
```

直觉：

```text
越靠后的 object commitment 越贵，需要更强证据才能留下。
```

## 12. Risk Wallet 总成本公式

对每个已经通过初步 verification 的 claim `o`，如果它不在保护前缀中，则计算：

```text
cost(o) =
    base_ledger_cost(o)
  + vote_gap_cost(o)
  + lift_gap_cost(o)
  + clip_risk_cost(o)
  + knockoff_cost(o)
  + late_position_cost(o)
```

当前主实验中 knockoff cost 关闭，所以实际为：

```text
cost(o) =
    [0.05 if o in L(I), else 0.38]
  + max(0, K - V(o)) * 0.16
  + max(0, 1 - lift(o)) * 0.24
  + max(0, r_clip(o) - 0.755) * 7.0
  + late_position_cost(o)
```

其中：

```text
K = 3
lift(o) = V(o) - V_cf(o)
late_position_cost(o) = (rank(o) - 2 + 1) * 0.085, if rank(o) >= 2
```

## 13. Wallet 接受/拒绝规则

初始化：

```text
spent = 0
alpha = 1.10
```

按 caption 中 object rank 顺序处理 claims。

对每个 claim：

```text
projected_spent = spent + cost(o)
```

如果：

```text
projected_spent <= alpha
```

则接受：

```text
accept(o)
spent = projected_spent
```

否则拒绝：

```text
reject(o)
claim_verdict(o) = False
seq_budget_reject_claims.append(o)
```

### 13.1 Reward 机制

如果 claim 很强：

```text
ledger_supported(o) == True
V(o) == K
```

则返还一点预算：

```text
spent = max(0, spent - reward)
```

当前：

```text
reward = 0.12
```

作用：

```text
如果后续 object 虽然靠后，但证据非常强，不应该被 late cost 过度惩罚。
```

## 14. Worked Example

假设 caption 抽出：

```text
rank 0: man
rank 1: horse
rank 2: car
rank 3: dog
rank 4: umbrella
```

前两个 protected：

```text
man   -> accepted, cost=0
horse -> accepted, cost=0
```

### 14.1 car

证据：

```text
ledger_supported = True
V(car)=3
V_cf(car)=0
lift=3
r_clip=0.740
rank=2
```

成本：

```text
ledger cost = 0.05
vote gap    = (3 - 3) * 0.16 = 0
lift gap    = max(0, 1 - 3) * 0.24 = 0
clip cost   = max(0, 0.740 - 0.755) * 7.0 = 0
late cost   = (2 - 2 + 1) * 0.085 = 0.085

total cost  = 0.135
```

接受：

```text
spent = 0.135
```

触发 reward：

```text
spent = max(0, 0.135 - 0.12) = 0.015
```

### 14.2 dog

证据：

```text
ledger_missing = True
V(dog)=2
V_cf(dog)=1
lift=1
r_clip=0.780
rank=3
```

成本：

```text
missing cost = 0.38
vote gap     = (3 - 2) * 0.16 = 0.16
lift gap     = max(0, 1 - 1) * 0.24 = 0
clip cost    = (0.780 - 0.755) * 7.0 = 0.175
late cost    = (3 - 2 + 1) * 0.085 = 0.170

total cost   = 0.885
```

若当前：

```text
spent = 0.015
```

则：

```text
0.015 + 0.885 = 0.900 <= 1.10
```

所以接受。

### 14.3 umbrella

证据：

```text
ledger_missing = True
V(umbrella)=2
V_cf(umbrella)=2
lift=0
r_clip=0.790
rank=4
```

成本：

```text
missing cost = 0.38
vote gap     = 0.16
lift gap     = 0.24
clip cost    = (0.790 - 0.755) * 7.0 = 0.245
late cost    = (4 - 2 + 1) * 0.085 = 0.255

total cost   = 1.28
```

如果当前已经：

```text
spent = 0.900
```

则：

```text
0.900 + 1.28 > 1.10
```

所以拒绝 `umbrella`。

## 15. Reject、Rescue 与 Enforcement

### 15.1 Reject 来源

一个 claim 可能被以下机制拒绝：

```text
1. claim verification hard no
2. counterfactual hard reject，如果开启
3. CLIP hard veto
4. detector hard veto，如果开启
5. knockoff hard veto，如果开启
6. wallet budget overflow
```

当前 `exp724` 中主要启用：

```text
claim verification hard no
CLIP hard veto
wallet budget overflow
```

counterfactual 不直接 reject，只增加 cost。

detector 和 knockoff 在当前 CHAIR run 中关闭。

### 15.2 Rescue 来源

某些 claim 可以被辅助证据救回：

```text
self-object ledger rescue
low-risk ledger rescue
counterfactual lift rescue
detector rescue
```

当前配置：

```text
CLAIM_RESCUE_SELF_LEDGER=True
CLAIM_RESCUE_LEDGER_LOWRISK=True
CLAIM_RESCUE_COUNTERFACTUAL_LIFT=True
CLAIM_RESCUE_SKIP_SEQ_REJECTED=True
```

关键点：

```text
如果 claim 已经被 sequential wallet 在后续位置拒绝，rescue 可以被跳过。
```

这保证 wallet 对 late high-risk claim 有最终控制权。

### 15.3 Enforcement

当前配置：

```text
CLAIM_REWRITE_CAPTION=False
CLAIM_ENFORCE_FORBIDDEN=True
CLAIM_ENFORCE_MODE=local
```

含义：

```text
不重新生成整句 caption；
对 rejected object mentions 做局部删除、替换或弱化。
```

重要注意：

```text
如果 CLAIM_REWRITE_CAPTION=False 且 CLAIM_ENFORCE_FORBIDDEN=False，
wallet 只会产生日志，不会改变最终 caption。
```

因此 enforcement 是 wallet 真正影响 CHAIR 输出的必要步骤。

## 16. POPE Horizon-One 方法

POPE 每个样本只问一个 object existence question：

```text
Is there a dog in the image?
```

因此没有 CHAIR 那样的长 caption sequence，也没有当前 CHAIR 的多 claim wallet。

POPE 对应的是 horizon-one object commitment：

```text
o = question 中被查询的 object
commitment = yes/no
```

当前 POPE 成功配置：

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

### 16.1 POPE 使用的证据

当前 POPE 主要使用：

```text
1. question 中的 object phrase
2. decoding-time object commitment risk
3. OWL-ViT detector score
4. yes/no logit bias calibration
```

Detector score：

```text
s_det(o) = max OWL-ViT score for object o
```

该值进入 runtime context：

```text
degf_yes_no_detector_score = s_det(o)
```

生成时控制器根据 detector evidence 和 object commitment risk 调整 yes/no bias。

直觉：

```text
视觉证据弱 -> 抑制过度 yes
视觉证据强 -> 避免过度抑制 true positive
```

### 16.2 为什么 POPE 比 CHAIR 快

当前 POPE 不跑：

```text
self-object ledger
caption object extraction
multi-vote claim verification
counterfactual verification
caption enforcement
```

而且每个样本只生成很短回答：

```text
max_new_tokens = 3
```

所以 POPE 是轻量 horizon-one controller，CHAIR 是重型 sequential wallet。

## 17. CHAIR Wallet 伪代码

```text
Input: image I, initial caption c
Output: revised caption c'

claims = ExtractOpenVocabularyObjectClaims(c)
ledger = BuildSelfObjectLedger(I)

for each claim o in claims:
    V[o], N[o] = MultiVoteVerify(I, o)
    V_cf[o], N_cf[o] = MultiVoteVerify(blank_image, o)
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

## 18. POPE Horizon-One 伪代码

```text
Input: image I, question q about object o
Output: yes/no answer

o = ExtractQueriedObject(q)
s_det = DetectorScore(I, o)
r_obj = RuntimeObjectCommitmentRisk(I, o)

bias = CalibrateYesNoBias(
    base_bias,
    object_risk=r_obj,
    detector_score=s_det,
    margin_tau,
    margin_temp,
    max_abs_bias,
)

answer = GenerateYesNo(I, q, bias=bias)
return answer
```

## 19. 日志字段解释

CHAIR 日志中的 `[Claim Verify]` 行包含：

```text
candidates          抽取出的 object claims
verdicts            最终 claim verdict
yes                 real image verification yes counts
no                  real image verification no counts
offsets             claim 在 caption 中的位置
cf_yes              blank image yes counts
cf_no               blank image no counts
cf_reject           counterfactual hard reject 的 claims
late_unverified     late 且未充分验证的 claims
clip_risks          每个 claim 的 CLIP risk
clip_veto           CLIP 直接 veto 的 claims
detector_scores     detector scores
detector_veto       detector 直接 veto 的 claims
knockoff            knockoff margins
knockoff_veto       knockoff 直接 veto 的 claims
seq_budget          wallet trace
seq_reject          wallet 拒绝的 claims
rescue              rescue claims
```

其中 `seq_budget` 对每个 claim 记录：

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

这个 trace 可以用于逐个解释 claim 为什么被接受或拒绝。

## 20. 方法一句话总结

可以在报告中写成：

```text
Evidence-Calibrated Object Commitment Control treats hallucination as unsupported object commitment. For each object claim, the method collects evidence from self-object ledger, multi-vote claim verification, counterfactual lift, CLIP grounding risk, detector support, and sequence position. These evidence signals are converted into a cumulative risk wallet that protects early main-object commitments while constraining unsupported later commitments. In POPE, the same principle is instantiated as a horizon-one detector-calibrated yes/no object commitment controller.
```

中文表述：

```text
该方法将幻觉视为缺乏视觉证据支持的对象承诺。对于每个对象承诺，方法收集 self-object ledger、多轮 claim verification、counterfactual lift、CLIP grounding risk、detector support 和序列位置等多源证据，并将证据不足转化为可累积的风险成本。CHAIR 中，该成本由 sequential risk wallet 控制，从而保护前期主物体召回，同时约束后续高风险对象；POPE 中，相同思想退化为单步的 detector-calibrated yes/no object commitment controller。
```

## 21. 当前局限与后续改进

1. Open-vocabulary extraction 比 COCO extraction 更干净，但当前仍是启发式 noun phrase chunker，可能抽到非物体短语。
2. Self-object ledger 是弱正证据，不是 oracle，不能当 GT 描述。
3. CHAIR 高性能配置推理开销较大，因为包含 3 次 ledger、3 次 verification、3 次 counterfactual verification。
4. 当前 POPE 成功配置没有启用 ledger 和 claim verification，因此速度显著快于 CHAIR。
5. 下一步可以做 risk-triggered evidence collection：只对 late/high-risk/ledger-missing claims 触发昂贵的 verification，从而降低推理时间。
