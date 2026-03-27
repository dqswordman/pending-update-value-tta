# 01｜Intervention-Calibrated TTA 实验计划（NeurIPS 2026 版）

## 0. 本文件的作用
这是一份给**人**看的实验总计划，用来在真正启动大规模 Codex 跑实验之前，把：
- 研究命题
- 数据集组合
- 基线范围
- 评测协议
- 风险控制
- 论文交付物

全部钉死。  
目标不是“先写一个大概方向”，而是直接把这条线推到**可支撑 NeurIPS 主会完整投稿**的实验级别。

---

## 1. 题目与中心命题

### 暂定题目
**从预测置信到更新价值：Intervention-Calibrated Test-Time Adaptation**

### 核心 thesis
当前无标签 TTA 默认把“当前样本/当前 batch 的预测置信或 entropy”当作是否应该更新的依据；  
本项目主张：真正应该被估计的一等对象不是当前 state 的“看起来好不好”，而是**一次待执行更新动作的反事实价值**——即这次更新到底会带来净收益，还是会造成有害漂移。

### 一句话实验目标
用最小但足够强的证据链证明：

> **current uncertainty != update value**

更具体地：
1. 存在**当前置信分布近似一致**的情形，但一次测试时更新会产生**相反符号**的真实收益；
2. 因此，TTA 的控制对象应从 state-centric 变成 action-centric；
3. 用一个简单、受限、单卡可跑的 intervention-gated 规则，就能显著降低 harmful updates。

---

## 2. 对投稿标准的直接约束（按 NeurIPS 2026 设计）
NeurIPS 2026 Main Track 明确区分 General / Theory / Use-Inspired / Concept & Feasibility 等 contribution type，并要求论文 checklist、代码/数据可复现、compute reporting，以及对使用 agents/LLMs 的内容负责。  
因此本项目的实验计划必须满足：

1. **主体创新不是新分数/新证书**
   - diagnostics 只能是验证层；
   - 主体必须体现在“新问题定义 + 新原则”。

2. **代码必须可自洽**
   - 单机单卡可运行；
   - 不依赖闭源 API；
   - 能从公开数据与公开预训练模型起跑。

3. **实验不能只有 toy**
   - 必须有 1 个 synthetic 机制实验；
   - 必须有 1 个标准 corruption stream；
   - 必须有 1 个真实 spurious-correlation 数据集（优先 Waterbirds，失败则 CelebA fallback）。

4. **结果表达不能夸大**
   - 论文里不能把“我们估计了风险”写成主体贡献；
   - 只能说“我们把研究对象从预测状态转成更新动作价值，并用最小 formal + empirical 证据支持它”。

---

## 3. 最佳数据集组合选择

### 3.1 推荐投稿主组合（最佳）
#### A. Synthetic：ColoredMNIST（由 MNIST 生成）
**作用**：机制级 separation  
**为什么必须要有**：
- 它可以精确控制 spurious correlation flip；
- 可以构造 “same-confidence / opposite-update-value”；
- 是最干净、最直接证明 central thesis 的地方。

#### B. Real-1：CIFAR-10 + CIFAR-10-C mixed / continual stream
**作用**：标准 TTA / CTTA 真实 benchmark  
**为什么必须要有**：
- CIFAR-10-C 是最常用、最轻量、最容易与 TENT / EATA / DeYO / COME 对齐的 corruption benchmark；
- 可以自定义 mixed-stream / evolving-stream，近似 CCC 的小型版，但计算量远低于长时 CCC；
- 最适合做单卡完整 sweep 与 3-seed 稳定对比。

#### C. Real-2：Waterbirds（首选）
**作用**：真实 spurious correlation 数据集  
**为什么首选它**：
- 你的 thesis 不只是“corruption 下何时 update”，而是“spurious 依赖导致 current uncertainty 失真时，update value 才是正确对象”；
- Waterbirds 比纯 corruption benchmark 更能打中这条论点；
- 数据规模小，单卡可跑，适合 binary classification + small-batch online adaptation。

### 3.2 运行层面的现实修正
**Waterbirds 仍然是最优投稿版选择，但不建议把首次端到端实验的成败绑定在它上面。**

原因：
- WILDS 官方生态里 Waterbirds 自动下载在 2025–2026 出现过公开 issue；
- group_DRO / WILDS 社区仍把它当标准数据集，但自动拉取链路并不总是稳定。

因此执行策略固定如下：

#### 默认执行顺序
1. **先跑：ColoredMNIST + CIFAR-10-C**
2. **再补：Waterbirds**
3. 若 Waterbirds 下载或 metadata 有问题，立即切换到：
   - **CelebA（Blond_Hair vs Male）**

### 3.3 最终固定的数据集决策
#### 你应该下载的组合
**必下**
- MNIST
- CIFAR-10
- CIFAR-10-C

**强烈建议下载**
- Waterbirds

**Waterbirds 如果拿不到，则下载**
- CelebA

### 3.4 为什么不是只用 CIFAR-10-C + ColoredMNIST
因为 reviewer 会很容易提出这类攻击：
- “只证明了 toy mechanism”
- “只在 corruption 上成立，和 spurious feature 不同”
- “没有展示 current confidence 在真实 shortcut 数据中也会错配 action value”

所以如果你要追求**完整主会级别**而不是只做一个概念展示，真实 spurious 数据集基本是必需的。

---

## 4. 数据集下载与目录规范

### 4.1 目录结构（固定）
```text
project_root/
  data/
    mnist/
    cifar10/
    cifar10_c/
    waterbirds/          # 若成功下载
    celeba/              # Waterbirds 失败时启用
  docs/
    01_experiment_plan.md
    02_topic_experiment_spec.md
    03_general_execution_rules.md
  paper/
    neurips_2026_template/
  src/
  outputs/
  logs/
```

### 4.2 下载来源
#### MNIST
- 官方主页：<https://yann.lecun.org/exdb/mnist/index.html>
- 也可以直接通过 torchvision 自动下载。

#### CIFAR-10
- 官方主页：<https://www.cs.toronto.edu/~kriz/cifar.html>
- 建议直接通过 torchvision 自动下载。

#### CIFAR-10-C
- 官方 GitHub/发布页：<https://github.com/hendrycks/robustness>
- 建议直接下载 `.npy` 版本并校验 md5/文件尺寸。

#### Waterbirds
- group_DRO 官方仓库：<https://github.com/kohpangwei/group_DRO>
- WILDS 官方仓库：<https://github.com/p-lambda/wilds>
- 下载时先记录原始来源与版本号。

#### CelebA（Waterbirds fallback）
- 官方页面：<https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html>
- 若用 torchvision 版本，也要在日志里记清楚切分和标签字段。

### 4.3 下载完成后你需要检查的事
1. 文件夹是否存在并非空；
2. 样本数是否大致正确；
3. label / metadata 是否能被脚本正常读到；
4. 是否已经写入 `DATA_MANIFEST.md`；
5. 是否能跑通 10 个 batch 的 dry run。

---

## 5. 研究问题（Experiment Questions）

### EQ1
**是否存在 current confidence 相近，但 one-step update 真实收益符号相反的 regime？**  
这是整篇论文最重要的问题。

### EQ2
**如果存在这种分离，那么单纯依赖 entropy / max-prob / agreement 的 state-level 决策是否不够？**  
这对应最小 separation 证据。

### EQ3
**一个简单的 intervention-gated 决策原则，是否能在不依赖标签的情况下减少 harmful updates？**  
这是方法层最小可行主张。

### EQ4
**这种收益是否不仅在 toy/synthetic 成立，也在 corruption stream 与真实 spurious dataset 上成立？**  
这是 reviewer 最关心的“不是只在玩具世界成立”的部分。

### EQ5
**这种改进是否来自“正确地控制更新动作”，而不是来自更复杂的 backbone / 更多训练技巧？**  
这要求 backbone 与更新算子都尽量保持简单。

---

## 6. 方法规格（实验版，不追求一次定到最终论文版）

## 6.1 基本对象
- 当前模型：`θ_t`
- 当前 batch：`B_t`
- 候选一小步更新：`U(θ_t, B_t)`  
- 更新后的模型：`θ'_t`

我们要估计的不是：
- `quality(state_t)`  
而是：
- `value(update_t) = risk(θ_t) - risk(θ'_t)` 的无标签 proxy。

## 6.2 先固定一个最简更新算子
### 首选
**BN-only one-step entropy minimization**
- 原因：最经典、最轻、最适合 separation；
- 能与 TENT / EATA / COME / DeYO 对齐；
- 不会因为引入 LoRA / adapter 把论文重心弄偏。

### 次选（只在必要时开）
**last-layer pseudo-label / consistency one-step update**
- 仅当 BN-only 在某数据集上完全不起作用时使用；
- 必须写清为何需要更换更新算子。

## 6.3 Intervention proxy 的最简构造
不要一开始设计复杂系统。先做一个**可证伪、可替换、可实现**的简单版本：

### Step A：split shadow update
把 `B_t` 切成 `A_t` 和 `H_t`
- 用 `A_t` 做一小步 shadow update 得到 `θ^shadow_t`
- 在 `H_t` 上比较更新前后的无标签代理变化

### Step B：用 3 个量组成 proxy
1. **consistency gain**
   - 更新后增强视图之间的一致性是否提升

2. **entropy drop**
   - 更新后平均 entropy 是否下降

3. **anchor drift penalty**
   - 对“高置信 + 接近源特征原型”的样本，更新前后预测/特征漂移是否过大

### Step C：构成一个线性或排名式 value proxy
```text
hat(V)_t = a * consistency_gain
         + b * entropy_drop
         - c * anchor_drift
```

### Step D：commit rule
- 若 `hat(V)_t > τ_pos` 且在 2–3 个 split / augmentation 上符号一致，则 **commit**
- 若 `hat(V)_t < τ_neg` 且连续多次为负，可触发 **reset**
- 否则 **skip**

> 注意：论文的主体不是这个 proxy 本身。  
> 这个 proxy 只是为了验证“action-centric 视角比 state-centric 视角更对”。

---

## 7. 基线选择（必须覆盖足够广，但不能失控）

### 7.1 必跑基线
1. **Source-only**
   - 不更新
   - 是所有 harmful update 讨论的基本参考系

2. **TENT**
   - 经典测试时熵最小化

3. **EATA**
   - 更稳的 sample filtering + regularization 路线

4. **DeYO**
   - 专门针对 biased / non-i.i.d. 情况下 entropy 失真的思路

5. **COME**
   - 最近期、最贴近“entropy 需要被保守地控制”的原则型方法

### 7.2 附加强化（可选）
6. **SAR**
7. **POEM**
8. **ASR**
9. **Monitoring Risks in TTA**（作为 diagnostic 对照，不一定是 performance baseline）

### 7.3 不建议一开始就上的东西
- 大量 VLM / LLM TTA 变体
- 多个 backbone 大扫表
- LoRA/adapter 大规模技巧对比
- 复杂 online ensemble

先把**问题定义**打穿，再谈扩展。

---

## 8. 评测协议（这是 reviewer 最容易挑刺的地方）

## 8.1 主协议：prequential / deployment-faithful
每个时间步：
1. 用当前模型对当前 batch 做预测；
2. 根据无标签信息决定是否更新；
3. 更新只作用于未来 batch；
4. 统计整个 stream 的 cumulative risk / error。

### 为什么主协议必须这样设
因为你的题目关心的是“这次更新动作值不值得做”，不是“在同一 batch 上做了更新后看起来分数有没有升”。

这更接近真实部署，也更符合你的 intervention framing。

## 8.2 对比协议：literature-style same-batch post-update evaluation
为了和既有 TTA 文献可比，附录里再给一套标准 same-batch post-update 指标。  
这样 reviewer 就很难说“你只是在换 evaluation protocol 逃避比较”。

---

## 9. 主指标与机制指标

### 9.1 主指标（必须）
1. **Cumulative Error / Risk**
2. **Average Stream Accuracy**
3. **Harmful Update Rate**
   - 一次 commit 后，相对于不更新的 oracle 对照，真实性能变差的比例

### 9.2 机制指标（必须）
4. **Beneficial-Update Precision**
5. **Beneficial-Update Recall**
6. **Commit Frequency / Update Budget Used**
7. **Collapse Rate / Prediction Diversity Drop**
8. **Worst-Group Accuracy**（用于 Waterbirds / CelebA）

### 9.3 分析图（必须）
9. `hat(V)_t` 与真实 update gain 的散点/校准图
10. same-confidence / opposite-value 的案例图
11. 不同 regime 下 commit / skip / reset 的比例图

---

## 10. Formal / semi-formal 输出（最小足够）
这篇论文不用一开始追求大而全 theorem。  
**最稳策略**是：

### Claim 1：Separation proposition
在两个 latent regimes 中，若当前可观测 state 统计近似相同，但同一 bounded update 的真实风险变化符号相反，则任何只依赖 current confidence / current entropy 的 policy 都不能同时在两者上可靠地决定是否更新。

### Claim 2：Principle claim
若 shadow update 在 split/augmentation 间给出稳定正信号且 anchor drift 受控，则基于 estimated update value 决定 commit 的 policy 相比 always-adapt 会降低 harmful-update rate。

> 这里最重要的是：formal claim 必须连接到**方法设计和决策改变**，不能只是分析某个 score。

---

## 11. 必跑实验清单（按执行顺序）

## Phase 0：环境与 sanity（必须）
- [ ] 建立 deterministic seed pipeline
- [ ] dry-run 所有 dataset loader
- [ ] 训练或加载 source model
- [ ] 跑通 Source-only / TENT 最小版
- [ ] 写入 `DATA_MANIFEST.md` 与 `RUN_LOG.md`

## Phase 1：Synthetic separation（必须）
### 数据
ColoredMNIST

### 要验证什么
- 相近的 current confidence / entropy
- 相反的真实 post-update gain
- blind update 会伤害某些 regime
- intervention-gated rule 能降低 harmful update

### 这是整篇论文里最重要的一张图
如果这一步做不出 sharp separation，整条题都要重审。

## Phase 2：Corruption stream（必须）
### 数据
CIFAR-10-C mixed stream

### 要验证什么
- 在标准 TTA benchmark 中，action-centric gate 不是 toy-only
- 能以较低 commit 频率换来更低 harmful update rate
- 对 TENT / EATA / COME 的对比是成立的

### 推荐 stream 设计
- severity mix：1–5
- corruption mix：10–15 种
- stream type：piecewise constant + slowly drifting 各一套

## Phase 3：真实 spurious dataset（强制，除非下载失败）
### 首选
Waterbirds

### fallback
CelebA（Blond_Hair vs Male）

### 要验证什么
- current confidence 在真实 shortcut 情况下会错判是否值得更新
- intervention-gated 规则能减少 shortcut-induced harmful updates
- worst-group 指标不能恶化

## Phase 4：Ablation（必须）
1. 去掉 anchor drift penalty
2. 去掉 consistency gain
3. 只用 entropy gate
4. 只用 current max-prob gate
5. split 次数从 1 → 3
6. 阈值稳定性
7. update magnitude 稳定性

## Phase 5：robustness & writing support（建议）
1. 2–3 seeds
2. backbone 小幅替换（可只做一个）
3. 生成 paper table / figure script
4. 自动导出 appendix 附图

---

## 12. 最少需要的表和图

### 主文建议最少 3 表 + 4 图
#### Table 1
主 benchmark：Source/TENT/EATA/DeYO/COME/Ours  
指标：cumulative risk、harmful-update rate、avg accuracy

#### Table 2
spurious dataset：avg acc、worst-group acc、harmful-update rate

#### Table 3
ablation：去掉 proxy 组成项、去掉 gate、一律 adapt、一律 skip

#### Figure 1
概念图：state quality 与 update value 不是同一对象

#### Figure 2
ColoredMNIST separation 图（最重要）

#### Figure 3
`hat(V)` vs true gain 校准/散点图

#### Figure 4
stream 时间轴：何时 commit/skip/reset 以及对应真实 gain

### 附录图
- extra seeds
- extra stream types
- threshold sweeps
- failure cases

---

## 13. reviewer 会挑的毛病，以及实验上怎么提前堵住

### 攻击 1：这只是新 score，不是新方向
**堵法**：
- 主文第一段就写：主体是研究对象转移，不是 proxy；
- 做 “replaceable proxy” ablation，说明换一个近似 proxy，主结论仍成立。

### 攻击 2：只在 toy 上成立
**堵法**：
- 必须有 CIFAR-10-C + Waterbirds/CelebA；
- 且主表不是只有 toy。

### 攻击 3：evaluation protocol 不可比
**堵法**：
- 主文主协议用 prequential；
- 附录给 same-batch 文献标准对照。

### 攻击 4：改善来自更少更新，而不是更聪明更新
**堵法**：
- 报告 commit budget；
- 加入“随机稀疏更新 / fixed-budget 更新”对照。

### 攻击 5：只是对某个更新算子有效
**堵法**：
- 主实验固定 BN-only；
- 附录加一个 last-layer update 验证可迁移性。

### 攻击 6：没有理论价值
**堵法**：
- 至少给出 separation proposition；
- 让 theorem/proposition 直接指向“为什么 current confidence 不足以当 action proxy”。

---

## 14. 资源预算（按单卡 24GB）
### 必跑预算
- ColoredMNIST：< 1 GPUh
- CIFAR-10 source 训练/加载 + CIFAR-10-C 流：2–4 GPUh
- Waterbirds fine-tune + online eval：2–4 GPUh
- ablation：1–3 GPUh

### 合计
大致 **6–12 GPU 小时** 可以完成主线。  
若做多 seeds + fallback dataset + 附录强化，可能到 **12–18 GPU 小时**。

---

## 15. 成功/失败判定规则

### 这条题算“成立”的最低条件
1. Synthetic 上必须出现 clear separation；
2. CIFAR-10-C 上必须看到：
   - harmful update rate 明显下降；
   - 且 average accuracy / cumulative risk 不显著恶化；
3. Waterbirds/CelebA 上必须看到：
   - shortcut/spurious 场景下 intervention-gated 更稳；
   - worst-group 不恶化到不可接受。

### 哪些情况说明这题要降级或重构
1. synthetic 上根本做不出 separation；
2. 所有真实数据上都只是“少更新，所以更稳”，但完全不能说明 update value 被更好地估计；
3. proxy 完全不可替换，且严重依赖某个技巧；
4. 真实数据只能在 same-batch 文献协议下好看，在 prequential 主协议下不成立。

---

## 16. 一旦数据下载完成，下一步如何切换到 Codex
你会把下面文件放进项目根目录：
- `docs/02_topic_experiment_spec.md`
- `docs/03_general_execution_rules.md`
- `paper/neurips_2026_template/`
- `data/...`

然后把 `02_codex_master_prompt.md` 的内容粘给 Codex。  
Codex 的任务不是“帮你写点代码”，而是：
1. 看懂 spec；
2. 检查数据；
3. 搭实验；
4. 跑完主线；
5. 生成表图；
6. 写完论文；
7. 给出最终可提交的项目树。

---

## 17. 这份计划的最终结论
### 最佳基准组合（投稿版）
**ColoredMNIST + CIFAR-10-C mixed stream + Waterbirds**

### 最稳执行组合（先启动）
**ColoredMNIST + CIFAR-10-C mixed stream**

### Waterbirds 下载失败时的替代组合
**ColoredMNIST + CIFAR-10-C mixed stream + CelebA**

这就是最适合你当前题目、单卡预算、以及 NeurIPS 主会审稿逻辑的组合。


---

## 18. 参考链接（供你与 Codex 查阅）
### NeurIPS 官方
- NeurIPS 2026 CFP：<https://neurips.cc/Conferences/2026/CallForPapers>
- NeurIPS 2026 Main Track Handbook：<https://neurips.cc/Conferences/2026/MainTrackHandbook>
- NeurIPS Paper Checklist：<https://neurips.cc/public/guides/PaperChecklist>
- NeurIPS 2026 E&D CFP（仅作对比，不是本项目推荐投稿轨）：<https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets>

### 数据集
- MNIST：<https://yann.lecun.org/exdb/mnist/index.html>
- CIFAR-10：<https://www.cs.toronto.edu/~kriz/cifar.html>
- CIFAR-10-C：<https://github.com/hendrycks/robustness>
- WILDS：<https://wilds.stanford.edu/datasets/>
- Waterbirds / group_DRO：<https://github.com/kohpangwei/group_DRO>
- CelebA：<https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html>

### 代表性 TTA 论文 / 邻近工作
- TENT：<https://openreview.net/forum?id=uXl3bZLkr3c>
- EATA：<https://proceedings.mlr.press/v162/niu22a.html>
- DeYO：<https://openreview.net/forum?id=9w3iw8wDuE>
- COME：<https://openreview.net/forum?id=506BjJ1ziZ>
- Monitoring Risks in TTA：<https://openreview.net/forum?id=k14ktterKG>
- POEM：<https://openreview.net/forum?id=qamfjyhPeg>
- Reliable TTA via Agreement-on-the-Line：<https://openreview.net/forum?id=iEFMwP5wng>
- ASR（reset 路线）：<https://arxiv.org/abs/2603.03796>
