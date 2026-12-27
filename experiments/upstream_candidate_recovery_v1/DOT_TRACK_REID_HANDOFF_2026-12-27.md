# ICME 新路线研究交接：多实例轨迹生成 + 文本重识别

日期：2026-12-27。本文是给后续科研 AI 的独立审计交接，不是论文成果或发布许可。先读原始文件、最新日志和已完成实验；现有代码和运行任务不要覆盖。

## 1. 研究目标与执行约束

- 当前论文主线为 RVOS，保持 clip-level online：K=8，当前 clip 内允许双向交互，跨 clip 只读已到达历史；禁止未来 clip、历史掩码反写、离线全视频挑选。
- 新方法目标：相对冻结 P1 在 train529 严格视频分组五折 OOF exact96 expression-macro J&F 至少 +1.8，五折均正，最差切片不退化。之后才能冻结做外域和原生评估；不要为了过线改数据集、指标、阈值或目标。旧 P1 及其已验证版本保留回退。
- train529 是开发域，fold0 已被反复查看，不能包装为独立新盲测。valid793、v4、extra223、外域 valid 按现有项目封存规则，不读标签做调参，不扫描官方隐藏测试。GT 仅用于训练或离线诊断，禁止进入推理功能。
- GPU0 已由另一个 ICML FeVOS 复现任务占用。绝不触碰 GPU0、其他人的进程或共享环境。现有 ICME 工作只使用用户明确授权的资源。优先 CPU 缓存审计。先查实际正在运行的任务与输出，不重复启动。
- 研究 AI 自主完成有证据、低风险的实验，不反复上交方案。一次有效产出必须是：A 可复现正增益；B 用证据排除一个假设；C 确认具体瓶颈。连续两轮无 A/B/C 则停下查因，路线可止损，目标不能降低。

## 2. 已有证据：旧 P1 的真正瓶颈

先读 `clip_set_selector_v2/dot_cpu_audit_20261227_1921/RESULT.md` 与 `report.json`。四折（1-4，共 409 个视频/表达，22,165 帧，142 缺失帧保持 P1）审计如下：

| 诊断 | 现有 IoU 监督版相对 P1 净增 |
|---|---:|
| 实际 fixed margin 1.25 | +0.41130 |
| 混合候选池 P1+SAM3+AMG、包含 KEEP 的逐帧 J&F Oracle | +14.13942 |
| 固定已预测 Top-1，仅 Oracle 决定是否替换 | +6.05876 |
| 固定实际替换决策，由 Oracle 选非 KEEP 候选 | +0.68494 |
| IoU Oracle（IoU 平局时以 J&F 乐观打破） | +14.01767 |

门控损失包含漏掉的正收益 +5.25260，以及错误替换的损害 0.39486。3387 帧的预测 Top-1 差值>0.5，3083 帧没有被替换；645 次切换有 97 次严重损失（<=-50）。因此现有门控是部署制约，候选排序也有较大误差。仅加候选池、换特征或放宽阈值不能自动解决。IoU/J&F Oracle 差约 0.12，不可把目标函数错配假定为全部原因。

**标签缓存错误：** `data_folds1to4_v2/node_jf_exact_v1.npz` 的 source=0 从旧 `full["jf"]` 读取，与真实 mask 的当前 exact96 scorer 不一致。76,317 个 P1 分支节点中 59,091 个差异>=0.05 J&F 点，平均绝对差 2.7402、最大 100。SAM3/AMG/KEEP 差异仅浮点量化量级。222,918 个节点已重算并保存 `clip_set_selector_v2/dot_cpu_audit_20261227_1921/node_jf_recomputed.npz`，Top-1 评价器数值 parity <=3.82e-6；固定阈值曲线 parity <=9.65e-9。不要覆盖旧 cache；新训练应显式引用并核对 corrected cache。旧 jf_avail_folds 的实际 +0.2420 可记录，但其标签有误，不宜据此否决 J&F 监督。

## 3. 最新新路线实际实现（截至 19:40）

- `extract_sam3_point_track_gate0_v1.py`：基于 SAM3-DMS，先取 P1 四分支第 0 帧非空 mask 的距离变换中心，然后可选 SAM2 AMG 四块重叠裁剪中心（兼顾小面积候选），最后加入 grid 点，去重后截断 max_objects。每个点创建一个 obj_id；只用 frame_index=0 注册，forward propagation 向前跟踪。输出 96×96 packed mask、frame_pos、obj_id、obj_ptr(256)、maskmem_mean(64)、object_score_logit、seed_points/point_sources 等。
- `audit_sam3_point_track_gate0_v1.py`：计算 GT-present 帧的 IoU>=0.5 覆盖率、贪心逐帧 union 覆盖率、按现有输出帧计算轨迹平均 IoU 及正负轨迹。后者不是可靠的整条轨迹纯度：未计缺失 GT-present 帧、GT-empty 误报，且多目标 GT 并集会低估正确单实例轨迹。
- 当前 3 分片任务已启动（`point_track_gate0_folds1to4_v1`，`point_track_gate0_full_shard{0,1,2}.log`），参数为 max_objects=48, grid_per_side=3, amg_seeds=32；19:40 时 31 个输出文件，三任务仍在运行。检查最新状态，不重复启动、不要停止。该输出只用于 Gate 0，尚无该新支路的已验证文本重识别器或实际五折净增。

### 12 个视频混合配置 pilot：真正观察到的结果

源：`point_track_gate0_pilot_final_v1/audit.json`（591 GT-present / 614 总帧）、旧池逐帧缓存及用原 score_masks_fast 重新评分。多个 pilot 子版本以符号链接拼接，种子数量有变化，不能当成固定 max_objects=48 的正式评估。

| 同样 12 个视频 | 数值 |
|---|---:|
| 旧混合池正确候选覆盖率（按实际候选截断） | 511/591 = 86.46% |
| 新 SAM3 点提示轨迹池覆盖率 | 531/591 = 89.85% |
| 旧池相对 P1 的 J&F Oracle 增益 | +23.03460 |
| 旧池＋新轨迹（不新增 EMPTY）Oracle | +30.36179 |
| 增加新轨迹的独立 Oracle 空间 | +7.32719 |
| 若同时新增 EMPTY Oracle | +34.34565（另有 +3.98386 来自清空动作，不能归给轨迹生成） |

反例 task_0013 单目标：每帧都有正确候选（90/90），但固定最佳轨迹在包含缺失帧的全视频 exact96 J&F 只有 55.42，旧 P1 97.51。说明每帧候选覆盖 ≠ 真实稳定轨迹；不宜据覆盖率直接训练重识别。task_0040 指向 7 个 GT 对象，单轨迹对并集 IoU>=0.5 不适合作为单实例覆盖判据；需要实例级匹配和集合级 union 评分。pilot 统计的原 `out_probs` 15,165 条记录全部为 1.0，不能当作质量分！

## 4. 代码级隐患与修复原则（在开发副本验证，勿直接修改运行中脚本）

1. 严格语言无关性：现在 seed_points 先读取表达相关的 P1 分支 mask，而且按 task/exp 建轨，不是真正语言无关生成器。保留现有混合池为对照，另建纯 AMG+grid，control 相同对象预算与采样；同一视频不同表达应共享完全相同的候选 ID 与 masks。不能把混合种子方法声称为语言无关。
2. 后出现/消失目标：当前只能第 0 帧注册 obj_id。先统计首帧不可见 vs 可见却漏检、遮挡重现、小目标覆盖，再决定是否加因果补种/轨迹 birth/death；不允许 GT 或未来帧触发。点空间去重不能替代 mask/身份去重，注意冗余轨迹。
3. 轨迹连续性：逐帧、固定轨迹、实例级/集合级 Oracle 分开。固定轨迹全 GT-present 分母必须计缺失为 0，空 GT 独立计误报；记录 ID switch、fragmentation、birth delay、每视频归一；不得只平均返回 token 的成功帧。当前 token 缺失直接 continue，mask 存在但没有 token 时应记录缺失而非悄悄抹掉候选；输出完整性的失败与算法失败分开。
4. 分数与身份：SAM3-DMS point prompt 把 obj_id_to_score 初始设为 1，`out_probs` 读的就是这个记录；另有 per-frame tracker score / object_score_logit。核对真实字段、有限性和判别力之后才可用于 rank，禁止把恒定值当置信度。obj_ptr 与 pooled memory 的数值有效不等于有语言判别能力。
5. 真实因果：SAM3 默认 `apply_temporal_disambiguation=True` 的完整传播用 hotstart_delay=15，并可能检查后续帧状态。当前点提示 add 后 parse_action_history 走 propagation_partial（源码显示绕开 super().propagate_in_video 的 hotstart buffer）；不要因此声称完整系统已满足因果。用相同前缀、种子、状态与精度，在完整视频和第 8/16/... 帧截断视频逐帧对齐 mask/ID/obj_ptr，检查实际输出 arrival frame；若增加检测/文本 prompt/动态补种，重新验证具体路径，禁止 future clip 和历史反改。完整传播默认延迟不符合 K8。

## 5. 下一步研究流程（按证据进退，不要直接堆模块）

### G0 生成门禁：先完成已有 409 视频提取和严格审计
- 确认所有 shard 退出码、任务 manifest、完整 NPZ、去重键 (video, task, frame_pos, obj_id)、帧序、缺失 mask/token、原始和新 cache hashes；分片失败则只修失败项。尽可能复用现有 cache。
- 统一以旧 P1+SAM3+AMG 实际 4/8/8 候选截断和相同 baseline 为参考。报告旧池、新池、联合池（同动作空间，EMPTY 单列）的 exact96 Oracle、逐帧覆盖、固定轨迹及固定轨迹集合覆盖、ID 持久性与预算曲线。按首帧可见、首次出现在后续 clip、多目标、小目标、遮挡/重现细分。视频级 bootstrap 和各折结果；不要以 12 视频 pilot 代替全量。已有项目定义目标轨迹覆盖 >=90%、竞争组 >=300 作为 G0 参考，但须用修正的实例级/轨迹级指标评估，不可用逐帧 IoU 或过滤缺失后的平均值冒充达标。
- 如果当前新轨迹没有显著独立覆盖/稳定轨迹收益，先诊断到底是种子缺失、漂移、中途新生还是 mask 质量；只验证有证据的改动。不训练重识别器。若更高预算才改善，报告时延、峰值显存与每视频计算量，不能称相同算力提升。

### G1 身份与语义门禁：冻结已通过 G0 的轨迹池
- 文本重识别研究的是同视频实例身份，用因果轨迹片段且只能访问当前 clip 和历史。按 GT 实例而非混合并集建立身份监督；缺失目标帧、同类干扰、无匹配、复数表达用显式独立标签。对于有长期动作/参照关系的表达，控制“证据尚未出现”与“目标物理不可见”不是同一状态。
- 先做轻量监督/探针：固定 token 和候选，比较 native tracker score / 静态 pooled 外观 / tracker obj_ptr+历史 / 文本条件轨迹证据。对照同场景文本互换、时间顺序打乱（仅改变预先提取的语义输入帧序，不改变 tracker 或 mask 的对应关系）、目标与参考对象互换、候选顺序置换；看实际条件 Top-1/Top-K、多目标 precision/recall、相对强质量基线、真实错误切片，不看 AUC 单项。
- 学到正确身份仍不保证 J&F 涨分，保留固定 P1 和显式 KEEP/no-target。用当前原输出 mask 重算 J&F 改进，Oracle 作为诊断单列，不参与部署。尤其检查原门控漏掉的 +5.2526 和严重误替换切片；任何方案不得复用 GT-derived gain 当部署特征。若文本互换没有预期下降、排序和行为净收益无法稳定改善，暂停设计新架构。

### G2 实际部署和泛化
- 完成严格视频级候选训练/内层阈值校准/外层 OOF，旧 P1 固定不改。测五折净收益、视频簇 CI、worst fold/slice、动作数量/Win/Lose、严重损失、在线延迟与显存。无外层阈值扫描。达到 +1.8 并五折均正才考虑 native、外域冻结验证，不得在这些数据上训练或调参。
- 因果头可选择单目标、多目标集合或无目标；保持同一个轨迹身份与历史承诺，若需重新识别必须以明确的因果语义证据支持，不能将低置信度等同于一定要切换。
- 文献边界：SOLA (Referring Video Object Segmentation via Language-aligned Track Selection, https://cvlab-kaist.github.io/SOLA/static/paper.pdf) 已有SAM2多轨迹、语言对齐及运动编码，使用完整视频双向传播。不可把“分割所有物体再文本选择”本身当新颖性。新工作的主张可围绕严格因果下的对象动态发现、稳定身份与重新确认，但须继续查近邻工作（如 AgentRVOS / OnlineRefer / SAMWISE）并用证据检验，不能仅凭此文档声明新颖。

## 6. 交付要求
每轮在独立版本目录记录：实验 ID、假设/竞争解释、哪一项因果对照可证伪、数据与 code/cache hash、实际命令、GPU/时间、逐表达结果与失败样本、门禁判决、ABC 中获得的证据及最佳可复现版本。当前 pipeline 正在运行，不要将计划或候选 oracle 当作已经达标。主要原始证据路径见第 2/3 节；完成后优先返回简洁中文结论及可复核文件路径。

本交接只新增文档，不改旧 P1、当前提取程序、checkpoint、任何 GPU 任务或评价口径。
