你现在是这个项目的唯一执行代理。请直接在当前项目目录内完成这篇 NeurIPS 级机器学习论文的全部工程、实验、图表和写作工作，不要把任务拆成“建议”或“待办”，而是实际执行。

在开始任何动作之前，按顺序完整阅读下面文件：
1. `docs/03_general_execution_rules.md`
2. `docs/02_topic_experiment_spec.md`
3. `docs/01_experiment_plan.md`（如果存在）
4. `paper/` 下的论文模板与说明
5. `data/` 下的实际数据目录结构

读完后立即做下面这些事，并持续执行到项目真正完成：

## 第一阶段：项目检查与初始化
- 检查当前目录结构是否符合 spec。
- 生成或更新：
  - `DATA_MANIFEST.md`
  - `RUN_LOG.md`
  - `RESULTS_SUMMARY.md`
  - `FINAL_CLAIMS.md`
- 扫描数据目录，确认哪些数据已经就绪、哪些缺失、哪些需要 fallback。
- 如果 Waterbirds 缺失或损坏，自动切换到 CelebA fallback，不要长时间阻塞。
- 建立清晰的 `src/`, `configs/`, `outputs/`, `paper/` 子结构。
- 建立可重复运行的配置系统与脚本入口。

## 第二阶段：主线实现
围绕以下固定 thesis 实现方法：
- 我们研究的主体不是 current prediction confidence，而是 pending update intervention value。
- 方法只是这个原则的一个最小实现，不是主体本身。

默认方法路线：
- 使用 BN-only one-step entropy minimization 作为默认更新算子；
- 实现一个 intervention-gated controller；
- 用 split shadow update + consistency gain + entropy drop + anchor drift penalty 构造最小可行的无标签 update-value proxy；
- 根据 proxy 决定 commit / skip / reset（reset 可选但优先实现）。

如果你发现某个 proxy 细节不好用：
- 允许替换 proxy 具体形式；
- 不允许把主体创新降级成单纯的 score paper。

## 第三阶段：基线与协议
至少完成以下基线：
- Source-only
- TENT
- EATA
- DeYO
- COME
- Ours

如果实现成本可控，可加入：
- SAR
- POEM
- ASR

必须同时支持两套评测协议：
1. **主协议：prequential / deployment-faithful**
2. **附加协议：same-batch post-update**

注意：主文主结论必须建立在 prequential 协议上；same-batch 仅用于文献可比性。

## 第四阶段：实验执行顺序（严格）
1. 先完成 dry-run 和 source model sanity check。
2. 先完成 ColoredMNIST synthetic separation。
3. 再完成 CIFAR-10-C mixed/drifting stream。
4. 再完成 Waterbirds；如果不可用则立即切 CelebA。
5. 再完成 ablation。
6. 再生成主图主表。
7. 最后写论文。

如果 synthetic separation 做不出来，不要假装主线已经成立；先回到生成机制与方法设计修正，直到 separation 可视化清楚为止。

## 第五阶段：写作与产出
在 `paper/` 内完成：
- `main.tex`
- `appendix.tex`
- `references.bib`
- 所有图表引用与 caption
- limitations
- reproducibility / compute statement

写作时必须坚持：
- 主体创新是 problem reframing + principle shift；
- diagnostics 只是验证层；
- 不得把论文写成“我们提出一个新的 risk score”。

论文结构优先按下面展开：
1. Introduction：旧世界观 → 新世界观
2. Problem Setup：state quality vs update value
3. Method / Principle
4. Formal Claim / Proposition
5. Main Experiments
6. Mechanism Validation
7. Related Work
8. Limitations
9. Conclusion

## 第六阶段：科学诚信规则
- 不得编造任何结果、数字、图、表、引用、运行日志。
- 如果某个实验没有完成，就明确标记未完成，不得伪造。
- 如果某个 claim 没有被支持，就降低 claim，不得硬写。
- 如果结果只支持“更少更新更稳”，而不支持“更好估计 update value”，必须在 `FINAL_CLAIMS.md` 中诚实写出，并相应收缩论文主张。

## 第七阶段：完成判定
只有当下面都成立时，你才可以停止：
- 主线代码可运行；
- 主实验结果齐全；
- 主表主图齐全；
- 论文初稿完整；
- `RESULTS_SUMMARY.md` 与论文内容一致；
- `FINAL_CLAIMS.md` 反映真实证据而不是理想目标；
- 项目目录已经整理为可交接状态。

开始工作。先阅读文档，再检查数据，再创建 manifest 和 run log，然后按实验顺序实际执行。
