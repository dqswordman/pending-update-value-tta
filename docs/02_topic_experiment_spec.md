# 02｜Topic-Specific Experiment Spec（给 Codex 读）

## 0. 你的角色
你现在负责把一个 NeurIPS 2026 主会级研究题目，从“方向 + 数据 + 模板”推进到：
- 可复现代码
- 完整实验
- 专业图表
- 可投稿水准论文草稿
- 附录、局限、复现实验说明

**你不能把题目降级成一个“新分数 / 新诊断 / 新监控量”论文。**  
这条线的主体创新必须始终是：

> **把无标签 TTA 的研究对象从当前预测状态，改成待执行更新动作的反事实价值。**

---

## 1. 题目固定
### 工作题目
**From Predictive Confidence to Update Value: Intervention-Calibrated Test-Time Adaptation**

### 中心命题
当前社区默认：
- current confidence / entropy 足以决定是否应该适配。

本项目要验证：
- 在关键 shift regime 下，真正决定行为的不是当前 state 的 uncertainty，
- 而是**一次候选更新动作的反事实收益**；
- 因此 TTA 应该从 state-centric 变成 action-centric。

---

## 2. 不可改变的科学边界
1. 不得把主体改写成：
   - 新 calibration score
   - 新 risk monitor
   - 新 certificate
   - 新 benchmark 统计

2. diagnostics / observables 可以有，但只能作为验证层。

3. 若实验中发现当前实现的 proxy 不行：
   - 允许替换 proxy 形式；
   - 不允许替换主体 thesis。

4. 若结果不足以支撑“新问题定义 + 新原则”：
   - 必须诚实降级 paper claim；
   - 不得伪装成重大创新。

---

## 3. 数据与优先级

### 3.1 必须支持的数据集
#### Synthetic
- ColoredMNIST（由 MNIST 构造）

#### Real-1
- CIFAR-10 source
- CIFAR-10-C corruptions
- 以 mixed / drifting stream 形式评测

#### Real-2
- Waterbirds（首选）
- 若数据不可用，则自动启用 CelebA fallback

### 3.2 数据集优先级
1. 先确认 MNIST / CIFAR-10 / CIFAR-10-C 正常
2. 先把 ColoredMNIST + CIFAR-10-C 主线跑通
3. 再接 Waterbirds
4. Waterbirds 若阻塞，立即切 CelebA，不要长时间卡死在下载问题上

---

## 4. 源模型与更新算子

### 4.1 源模型
#### ColoredMNIST
- 小 CNN 即可

#### CIFAR-10 / CIFAR-10-C
- 首选 ResNet-18 或 WRN-28-10
- 优先使用本地可重训、可复现的中小模型
- 若公开 checkpoint 更稳，也可以使用，但必须记录来源与 hash/commit

#### Waterbirds / CelebA
- ImageNet-pretrained ResNet-18 fine-tune
- 不要上更重的 backbone，除非主线全做完仍有空余预算

### 4.2 更新算子（默认固定）
**BN-only one-step entropy minimization**

若某个数据集无法应用 BN-only：
- 可在附录使用 last-layer one-step update
- 但主线优先保持一致更新算子，以避免混淆结论

---

## 5. 你要实现的核心方法（最小可信版本）
工作名可用：
- `IC-TTA`
- `Intervention-Gated TTA`
- `Action-Calibrated TTA`

### 5.1 核心变量
对每个 batch `B_t`：
1. 计算当前状态统计（entropy / max-prob / agreement）
2. 构造一个 shadow update
3. 用无标签 proxy 估计：
   - 这次 update 是不是可能有益
4. 决定：
   - `commit`
   - `skip`
   - `reset`（可选）

### 5.2 默认 proxy 设计
把 `B_t` 切成 `A_t` / `H_t`

- 用 `A_t` 对当前模型做一小步更新得到 `theta_shadow`
- 在 `H_t` 上计算：

1. `consistency_gain`
2. `entropy_drop`
3. `anchor_drift_penalty`

然后组合：
```text
hat_V = a * consistency_gain + b * entropy_drop - c * anchor_drift_penalty
```

### 5.3 默认决策规则
- `hat_V > tau_pos` 且多次 split/augmentation 一致：`commit`
- `hat_V < tau_neg`：`skip`
- 连续多步强负：可触发 `reset`

### 5.4 非核心但建议加上的机制
- source anchor prototypes
- small EMA teacher for smoothing
- budget-aware commit cap

---

## 6. 必跑基线
你至少要完成以下对比：

1. Source-only
2. TENT
3. EATA
4. DeYO
5. COME
6. Ours

### 可选扩展
7. SAR
8. POEM
9. ASR

### 注意
- 监控型方法（如 monitoring risk）可做分析对照，不一定要进入主结果表；
- 但 paper related work 必须覆盖它们，因为它们最容易被 reviewer 拿来质疑“你是不是只是在做 monitoring”。

---

## 7. 主协议与附加协议

### 7.1 主协议（必须）
**prequential / deployment-faithful**
- 在 batch t 上用当前模型预测
- 决定是否更新
- 更新影响未来 batch
- 统计整个 stream 的 cumulative risk / accuracy

### 7.2 附加协议（必须）
**same-batch post-update**
- 仅用于文献可比性
- 作为 appendix 或 secondary table

### 7.3 不允许偷换
最终 paper 不允许把 same-batch 指标当成唯一主结论。  
因为这会削弱本项目的 intervention framing。

---

## 8. 必须产出的指标
### 主指标
- cumulative error / risk
- average stream accuracy
- harmful update rate

### 机制指标
- beneficial-update precision
- beneficial-update recall
- commit ratio
- average predicted value per committed update
- collapse / diversity indicators
- worst-group accuracy（Waterbirds/CelebA）

### 分析图
- `hat_V` vs true gain scatter
- reliability / calibration style curve for action value sign
- timeline of commit / skip / reset
- same-confidence / opposite-value example plot

---

## 9. 必须完成的实验阶段

## Phase 0｜Project bootstrap
你先做这些，再跑大实验：
1. 检查数据目录
2. 生成 `DATA_MANIFEST.md`
3. 生成 `RUN_LOG.md`
4. 建立 config 系统
5. 跑通 dry-run
6. 确认 source models 可训练或可加载

## Phase 1｜Synthetic separation
这是必须先做的。  
要求：
- 明确设计两个 regime，使当前 confidence/entropy 近似相同
- 但同一小步更新的真实收益符号相反
- 画出 separation 图

如果这一步做不出来：
- 先不要硬推进论文写作
- 先回去修正 synthetic 生成机制

## Phase 2｜CIFAR-10-C stream
要求：
- mixed stream
- drifting stream
- 至少 3 个 seeds（若预算不足，最少 2 个并写清）

目标：
- 验证我们的 gate 不只是 toy-only
- 对比 TENT/EATA/DeYO/COME

## Phase 3｜真实 spurious dataset
Waterbirds 首选；拿不到就 CelebA。  
要求：
- binary classification
- 报 worst-group accuracy
- 报 harmful update rate
- 重点分析 spurious feature regime 下的 action mismatch

## Phase 4｜Ablation
必须做：
1. 去掉 consistency
2. 去掉 entropy term
3. 去掉 anchor drift
4. 只用 current entropy 决策
5. 只用 current max-prob 决策
6. 固定 commit budget 的随机 gate 对照
7. threshold sensitivity
8. split count sensitivity

## Phase 5｜Paper packaging
1. 自动生成主表
2. 自动生成主图
3. 导出 appendix 图
4. 写 paper
5. 写 limitations
6. 写 reproducibility appendix
7. 写 compute statement

---

## 10. Formal claim 目标
你至少要围绕下面两个 claim 组织 paper：

### Claim A：Separation
若两个 regime 在当前可观测 state 统计上近似不可区分，但对同一 bounded update 的真实风险变化符号相反，则任何只依赖 current state 的适配决策都无法稳定正确。

### Claim B：Principle
若 shadow update 在 split/augmentation 间给出稳定正信号，且 anchor drift 受控，则只在估计 update value 为正时 commit 的策略，会降低 harmful update rate。

### 注意
formal 部分可以是 proposition / theorem sketch / proof in appendix。  
但它必须服务于：
- 决策改变
- 方法设计改变
- 评测对象改变

---

## 11. 你必须优先防御的 reviewer 攻击
1. “只是新 score”
2. “只是 selective adaptation 的重命名”
3. “只是 monitoring，不是方法创新”
4. “只是因为更少更新”
5. “只在 toy 上成立”
6. “主协议和文献不可比”
7. “proxy 太 heuristic，没有 generality”

你的代码、实验和写作都要提前围绕这些攻击做防御。

---

## 12. 写作约束
### 12.1 主文必须清楚写出的句子
- 我们研究的对象不是 current prediction confidence，而是 pending update intervention value。
- 我们的方法只是这个原则的一个最小实现，不是唯一实现。
- diagnostics 只是验证层，不是主体贡献。

### 12.2 主文必须有的叙事顺序
1. 旧世界观
2. 关键反例 / separation
3. 新世界观
4. 最小原则与方法
5. 主结果
6. 机制验证
7. 局限与后续程序

### 12.3 不允许的写法
- 不允许标题里把某个 score 当主角
- 不允许声称“首次解决所有 TTA 风险问题”
- 不允许把 appendix 才出现的关键定义藏太后面

---

## 13. 文件与产物要求
你必须保证项目结束时至少有：

```text
project_root/
  DATA_MANIFEST.md
  RUN_LOG.md
  RESULTS_SUMMARY.md
  FINAL_CLAIMS.md
  src/
  configs/
  outputs/
    tables/
    figures/
    logs/
    checkpoints/
  paper/
    main.tex
    appendix.tex
    references.bib
```

### 额外要求
- 每个主表都要能从脚本一键重建
- 每张主图都要有生成脚本
- 所有随机种子记录在案
- 所有主要结果写入 `RESULTS_SUMMARY.md`

---

## 14. 决策优先级
当你面临取舍时，优先级严格按下面排序：

1. **科学正确**
2. **主体创新不漂移**
3. **主线实验完整**
4. **可复现**
5. **图表质量**
6. **附加扩展**

不要为了多跑一点附录，而牺牲主线的严谨性。

---

## 15. 如果结果不理想，允许的降级路径
### 可以降
- split 次数
- 真实数据集数量（保留至少 1 个真实 spurious 或 fallback）
- backbone 多样性
- 附录 sweep 范围

### 不能降
- synthetic separation
- CIFAR-10-C 主线
- action-centric framing
- harmful update analysis
- “不是新 score”的主体定位

如果降级后只剩下一个 diagnostics paper，那就是失败，不要假装成功。

---

## 16. 最终完成标准
只有当下面全部成立时，任务才算完成：

1. 主线实验全部跑完
2. 至少一版完整 paper 写完
3. 主表主图齐全
4. 结论和实验一致
5. 没有任何编造结果、虚假引用或未跑出的数字
6. 已明确说明局限和失败点
7. 项目树可交接给人类直接检查和继续修改


---

## 17. 必读链接（进入项目后先看）
### 会议规范
- NeurIPS 2026 CFP：<https://neurips.cc/Conferences/2026/CallForPapers>
- NeurIPS 2026 Main Track Handbook：<https://neurips.cc/Conferences/2026/MainTrackHandbook>
- NeurIPS Paper Checklist：<https://neurips.cc/public/guides/PaperChecklist>

### 数据与基线
- MNIST：<https://yann.lecun.org/exdb/mnist/index.html>
- CIFAR-10：<https://www.cs.toronto.edu/~kriz/cifar.html>
- CIFAR-10-C：<https://github.com/hendrycks/robustness>
- WILDS：<https://wilds.stanford.edu/datasets/>
- Waterbirds / group_DRO：<https://github.com/kohpangwei/group_DRO>
- CelebA：<https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html>
- TENT：<https://openreview.net/forum?id=uXl3bZLkr3c>
- EATA：<https://proceedings.mlr.press/v162/niu22a.html>
- DeYO：<https://openreview.net/forum?id=9w3iw8wDuE>
- COME：<https://openreview.net/forum?id=506BjJ1ziZ>
- Monitoring Risks in TTA：<https://openreview.net/forum?id=k14ktterKG>
- POEM：<https://openreview.net/forum?id=qamfjyhPeg>
- AGL / Reliable TTA：<https://openreview.net/forum?id=iEFMwP5wng>
- ASR：<https://arxiv.org/abs/2603.03796>
