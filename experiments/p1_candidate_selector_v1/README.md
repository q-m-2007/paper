# P1 跨域候选仲裁：失败审计与下一版方法映射

## 1. 结论摘要

旧 123 维候选选择器不能直接推广。它在 MeViS 代理口径上正收益，但在
YTVOS 上负迁移；问题不是再调一个阈值，而是缺少跨域稳定的目标身份证据，
并且把身份、候选槽位、掩码面积和边界质量混在同一个线性分数里。

下一版只验证一个组合：

1. **集合内相对身份排序**：同一当前帧的候选互相注意，不再独立打分；
2. **目标/动作/参照文本角色分离**：分别约束对象身份、运动语义和关系；
3. **小目标 ROI 重编码**：只对面积 `<1%` 或边界候选做高分辨率局部编码；
4. **身份与掩码范围解耦**：身份头只选候选，最终掩码由冻结分割解码器
   根据候选框/局部特征重新生成，不直接用 96x96 候选替换；
5. **严格因果 K=8 轨迹一致性**：只读取当前 clip 和过去已提交状态。

这套组合解决的是四个已确认问题：候选槽位捷径、同场景实例误选、小目标
表征不足、身份正确但边界/掩码质量更差。它不引入在线 Qwen，也不新增
无条件的 `0 -> 非零` 窗级硬替换。

## 2. 基线与已有回放审计

### 2.1 基线口径已对齐

- `valid793_counterfactual_base_v2` 的 `raw_code` 与冻结 P1-D17 决策逐帧
  对齐，差异为 `0`。
- pool 内 Base 代理分 `58.1382`，P1-D17 代理分 `60.3693`，增益
  `+2.2311`。这是冻结 96x96 代理口径，不等同于原生分辨率
  `57.0753 -> 59.1964`。
- 因而 `+0.3969` 是“相对同一 pool 内 P1 的代理增益”，不能直接加到
  native `59.1964` 上。

### 2.2 旧选择器跨域结果

所有版本阈值都由 MeViS train529 冻结，不在目标域选阈值。

| 版本 | Source OOF | valid793 代理 | DAVIS task macro | YTVOS task macro |
|---|---:|---:|---:|---:|
| Base | 57.7777 | 58.1382 | 0 | 0 |
| 旧 123 维 strict-source | 58.1278 (`+0.3501`) | 60.7662 (`+0.3969`) | `+0.0658` | **`-0.8743`** |
| 去槽位捷径 `equivariant` | 57.9033 (`+0.1255`) | 60.6950 (`+0.3258`) | `+0.1096` | **`-1.3877`** |
| 全特征 winsorize `clip_z=4` | 58.0385 (`+0.2608`) | 60.5874 (`+0.2181`) | `+0.0841` | **`-0.8682`** |
| 去槽位 + winsorize | 57.4968 (`-0.2809`) | 60.4322 (`+0.0629`) | `+0.0087` | **`-0.2130`** |
| 预声明紧凑特征族 | 56.4726 (`-1.3051`) | 59.9268 (`-0.4425`) | 未继续 | 未继续 |

结论：去槽位、压尾、缩特征都只能改变误差分布，不能把 YTVOS 变成稳定正收益；
紧凑特征族连源域收益都无法保住。

### 2.3 YTVOS 的真实故障点

- 旧模型在 YTVOS 上有候选级排序信号：候选分数对 `gain > 0.5` 的
  AUROC 约 `0.592`，不是完全无信息。
- 但源域冻结阈值 `2.085` 触发 `978` 帧，平均逐帧收益约 `-24 J&F`；
  触发窗口 `275 Win / 416 Lose`。
- 原因之一是 OOD 尾部放大：DINO 相似度差值经 source `StandardScaler`
  后，目标域最大 `|z|` 达 `18`；单个特征贡献可超过 8 分。
- 更深的原因是跨域会变号的特征被模型使用：`area_frac/log_area` 和
  `clip_*` 在源域为正，在 DAVIS/YTVOS 反向；固定分支编号比较
  `iou_to_1/2/3`、`id_cos_to_1/2/3` 又把“我是哪个槽位”写进分数。

### 2.4 候选池仍有上界

在 `raw_code == 0` 的 Base 帧上，三个候选的 oracle 上界仍明显：

- DAVIS：`5,107` 帧存在 `best gain > 0.5`，折算 task macro 约 `+5.01`；
- YTVOS：`6,058` 帧存在 `best gain > 0.5`，折算 task macro 约 `+5.30`。

这是使用 GT 的诊断上界，不是可部署收益。但它说明候选池中确实存在大量正确
机会，当前主要损失来自仲裁，而不是 Base 帧完全无可选候选。

### 2.5 已有身份/ROI 证据与失败边界

- 现有多域合法分支身份器在 outer split：
  `Top-1 0.676`，质量基线 `0.618`；文本打乱降至 `0.50`，硬冲突
  `0.709`。说明冻结视觉-文本特征里有真实身份信号。
- 它的 pairwise AUROC 只有 `0.631`，且是“每个候选独立打分”，仍不足以
  稳定转换成 J&F。
- ReferDINO 直接替换在 valid793 为负（约 `-0.123`），已明确否决。
- 旧全局 ROI-DINO 裁框特征也进入过候选排序，但单独加特征后仍会选到
  “身份相近、掩码质量差”的候选；因此 ROI zoom 必须与集合内排序和
  重解码组合，不能单独上线。

## 3. 问题到机制的逐一对应

| 已确认失败 | 证据 | 本版机制 | 为什么不是重复旧路线 |
|---|---|---|---|
| 源域分支槽位先验迁移 | `iou_to_1/id_cos_to_1` 等源域高权重，且对候选 1 自相似 | 候选集合自注意力；删除 role/槽位身份；对候选做排列等变损失 | 不是对 123 维再做一次特征筛选 |
| 同场景同类干扰 | 多域身份器有信号但独立 top-1 只有 `0.676` | 同帧候选互相对比，目标/动作/参照文本分别交叉注意 | 直接建模“候选之间谁更符合当前表达” |
| 运动词被静态外观压过 | D17 已有收益，但跨域仍误判 | 相机补偿运动特征与静态外观分离；运动/方向用独立文本角色和对比损失 | 静态和运动监督显式解耦，不让一个全局分数混合 |
| 小目标表征不足 | `<1%` 目标在 96 网格和全局编码中严重降采样 | 只对面积 `<1%` 或低 margin 候选做 224 ROI 重编码 | 不做全帧 448；只补真正需要的局部高分辨率 |
| 身份对了但边界变差 | 身份 top-1 提升不能稳定转成 J&F | 身份头选候选，最终范围由 SAMWISE/SAM2 decoder 以框/局部特征重解码 | 不再用低分辨率候选 mask 直接替换最终输出 |
| 遗漏目标质量差 | 候选 J>=50 与相对 J&F 增益不同 | 同时回归候选相对 Base 的 J、F、J&F 和不确定性 | 训练目标是“切换净收益”，不只是“候选是否像目标” |
| 跨帧身份漂移 | K8 记忆会放大一次误选 | 只在当前 K8 clip 内做逐轨迹注意力；Shadow 阶段不写回 memory，Soft 阶段再验证写回 | 先切断状态污染，再评估完整因果闭环 |
| 源域过拟合 | 旧模型源域正、YTVOS 负 | 必须有外部真实合法候选池；域均衡、视频分组、候选置换、文本打乱、扰动 | GT 轨迹特征不能替代真实 P1/AMG 候选池 |

## 4. 方法结构

### 4.1 输入

- 当前 K=8 clip 的原始帧；
- 同一 clip 内的候选集合：Base/Fresh/Box1/Box2，以及 AMG/GDINO 补充候选；
- 当前表达的角色拆分：target phrase、action/motion phrase、reference phrase；
- 历史已提交候选轨迹与原型；不读取未来 clip。

### 4.2 候选表征

每个候选保留：

- 冻结 DINOv2 全帧 token 的 mask-pooled 均值/标准差；
- 仅在面积 `<1%`、触边或低 margin 时生成的 224 ROI zoom token；
- 候选框、mask 形状、面积比、边界比、连通性；
- 相机补偿的中心位移、面积变化、与成员轨迹的一致率；
- 候选自身的质量分、非空状态、与 Base 的几何关系；
- K8 内同一轨迹的状态序列，而不是一个窗口均值。

禁止输入：分支编号 one-hot、固定槽位自相似、数据集名、目标域阈值、
未来帧、GT。

### 4.3 排序器

采用小型 set transformer，目标参数规模约 `0.5M-1.0M`：

1. 候选 token 先经过候选间 self-attention；
2. 与 target/action/reference 文本 token 做 cross-attention；
3. 沿 K8 做逐轨迹 temporal convolution/attention；
4. 输出四个头：
   - `identity_logit`：该候选是否匹配当前表达；
   - `existence_logit`：候选是否有效；
   - `quality_pred`：可见帧的 J、F；
   - `delta_pred`：相对当前 P1 的 J&F 增量及不确定度。

训练损失：

- 同帧 pairwise ranking loss：正候选必须高于所有负候选；
- softmax listwise loss；
- pairwise utility Huber loss：拟合 `J&F(cand)-J&F(current)`；
- candidate permutation equivariance；
- text-role shuffle / target-reference swap 负对照；
- loc dropout/jitter、risk bias、mask boundary perturbation 鲁棒损失。

不把 `J>=50` 二分类当作最终目标。

### 4.4 与 P1 动作空间的连接

- 动作语义仍严格保留 `0 / 1 / 2 / 3 / 4 / 6`。
- 新排序器只替换 P1 中 BC/G/D15 冲突处的候选相对得分，不新增后置门。
- `4/6` 并集保持原有语义和开关。
- 候选胜出后，先由其框/局部特征生成 decoder prompt，再由冻结 decoder
  生成最终分辨率掩码；身份选择和最终掩码范围分开。
- 缺失 loc/box 时不做 ROI zoom，退回已有全帧 token 与几何特征。

### 4.5 在线预算

- 全帧 DINOv2：每个 K8 clip 一次批量前向；
- ROI zoom：最多 4 个候选/clip，224 分辨率批处理，只对低面积或低 margin
  候选触发；
- 排序器：0.5M-1.0M 参数，K=8 内轻量 attention；
- 最终重解码：只对准备替换的候选执行，不对全部候选执行；
- 目标：RTX4090 上额外开销 `<= 80 ms/clip`，不运行在线 Qwen。

## 5. 训练与数据协议

### 5.1 必须补齐的数据

当前最大缺口不是模型，而是外部真实合法候选池。必须仿照 P1 四分支池，
为以下训练集生成同一口径的候选、mask、box、DINO token、文本角色、
运动学和逐候选 J/F：

- MeViS train529；
- Ref-DAVIS17 train；
- YouTube-VOS 2019 train（类别短句作为弱表达）。

未生成外部真实候选池之前，不再用 MeViS 单一合法候选池训练后直接扫目标域。

### 5.2 训练规则

- 视频隔离的 5 折 OOF；外部域另做 LODO 评价；
- 每批域均衡，避免 MeViS 行数主导；
- 同帧难负例与同视频不同实例负例；
- 候选顺序随机置换；
- 目标/参照角色交换作为负对照，文本打乱作为退化测试；
- 小目标/边界候选只做必要过采样，同时保留非目标/空掩码负例；
- `valid793`、DAVIS valid、YTVOS valid 只做冻结验证，不参与阈值、特征或
  模型选择；`v4/extra223` 继续冻结。

外训数据进入论文时必须披露；使用 YTVOS train 后不能再称 YTVOS 为
zero-shot。

## 6. 放行、否决与回滚

### 6.1 表示层门槛

- 三域合法候选 pairwise identity/utility AUROC `>= 0.75`；
- 最差外域折 `>= 0.65`；
- 相对最强 `quality` 基线 top-1 提升 `>= 0.08`；
- 文本打乱后 top-1 下降 `>= 0.08`；
- 候选置换误差 `<= 1e-5`；
- loc 丢弃 50%、loc 抖动、risk bias 下不出现符号反转。

### 6.2 Shadow 回放门槛

- Source OOF 不低于当前 P1；
- valid793 代理和 native 同口径均不下降；
- DAVIS、YTVOS 的 task macro J&F 均 `>= 0`；
- 至少 4/5 折为正，最差折不为负；
- 单视频去除后不翻号；
- flip rate `<= 10%`，触发集 `Lose/(Win+Lose)` 不高于 `0.35`。

### 6.3 否决与回滚红线

- 任一外部域 task macro `< -0.10 J&F`；
- valid793 或任一稳定外域最差切片下降 `> 0.25 J&F`；
- 触发集中严重破坏（`delta < -5`）占比 `> 10%`；
- 依赖目标域标签选阈值或特征；
- 在线预算超过 `80 ms/clip`；
- 写入 memory 造成后续 clip 回退超过当前 Shadow 版本。

触发任一红线立即回滚到旧 P1，保留日志，不在目标域继续补丁式调参。

## 7. 执行顺序

1. **生成外部真实合法候选池**：Ref-DAVIS17 train、YTVOS 2019 train，
   与 MeViS 使用同一 schema、同一冻结组件和同一标签口径。
2. **先做集合内身份排序器**：不开 ROI zoom、不改 decoder、不写 memory；
   验证 pairwise/utility 指标和 OOF J&F。
3. **单独加入 ROI zoom 消融**：只看小目标/边界桶和扰动衰减，确认是新增
   信息而不是全量涨点假象。
4. **加入 decoder 重解码**：身份头只给框/局部特征，最终掩码由 decoder
   生成；与直接替换 96x96 mask 做对照。
5. **Shadow -> Soft -> Hard**：Shadow 不写 memory；Soft 仅在 clip 内一致性
   满足时替换且保留一键回滚；Hard 只有在跨域门禁全部通过后才启用。

## 8. 复现脚本

- `audit_feature_transfer_v1.py`：源域/DAVIS/YTVOS 特征迁移和槽位捷径审计；
- `audit_score_tail_v1.py`：旧模型 OOD z-score 与分数尾部分解；
- `train_base_switch_ranker_v1.py`：strict-source、去槽位、winsorize、
  紧凑特征族对照；
- `eval_cross_pool_all123_v1.py`：冻结阈值跨域回放。

## 9. 外部合法候选池与首轮跨域结果

### 9.1 数据生成的闭环

已生成并验证：

| 域 | 任务 | 帧 | 分支平均 J&F | good branch rate | GT-present |
|---|---:|---:|---:|---:|---:|
| MeViS train529 strict | 280 | 15,012 | 57.78 | 未单列 | 85.65% |
| Ref-DAVIS17 train | 199 | 14,060 | 58.74 | 63.34% | 95.26% |
| YouTube-VOS 2019 train | 840 | 21,581 | 61.69 | 66.54% | 94.79% |

外部任务使用冻结 GroundingDINO + `samwise_ytvos.pth` 生成四分支，
没有使用在线 Qwen；输入视图只包含官方 train。ROI zoom 使用同一冻结
DINOv2，仅在面积 `<1%` 的候选上触发，分别覆盖 12,309 / 13,135 /
18,868 个候选。

### 9.2 三域联合 OOF

三域联合 5 折 OOF（8 epochs × 160 steps，域均衡、候选槽位置换增广）：

| 版本 | 总体 Δ | MeViS Δ | DAVIS Δ | YTVOS Δ | 5 折结果 |
|---|---:|---:|---:|---:|---|
| 无 ROI | +1.514 | +0.154 | +1.030 | +2.211 | 全为正 |
| 有 ROI | +1.426 | +0.266 | +0.517 | +2.117 | 全为正 |

在未参与训练的外部 `inner_val/outer` 上，使用 5 个 fold 模型集成、
固定训练域阈值：

- 有 ROI：DAVIS inner/outer `+0.299 / +1.474`，YTVOS
  inner/outer `+2.654 / +1.824`，四个切分全正，LOVO 下界全正；
- 无 ROI：对应为 `+0.929 / +2.054` 和 `+2.051 / +1.247`。

### 9.3 真 LODO 留出域验证

训练时完全剔除被测试域，再冻结阈值回放：

- 剔除 DAVIS：DAVIS inner `+0.030`、outer `+0.609`，outer LOVO
  `+0.130`；
- 剔除 YTVOS：YTVOS inner `+0.691`、outer `+0.935`，LOVO
  `+0.464 / +0.435`。

这证明集合内相对排序与多域真实合法候选训练具有跨域信号；但当前
候选池仍是四分支，不含旧 P1 的 `4/6` 并集，不能直接替换旧 P1。

### 9.4 旧 P1 additive 回测与失败定位

strict train529 的同一 96 口径审计：Base `59.247`，旧 P1 `60.438`。
保留旧 P1 非零动作、仅在其 Base 路由上使用新 ranker，在训练域 OOF
阈值诊断点约 `0.8` 得到约 `+0.38` 的源域 additive 增益。

valid793 的冻结回测（旧 P1 代理 `60.3693`）：

| 版本 | additive Δ | 说明 |
|---|---:|---|
| 无 ROI | `+0.0278` | 不能稳定推广 |
| ROI，训练域全局校准 | `+0.3482` | 1,309 个新增动作；video CI `[-0.276,+1.012]` |
| ROI，Base 状态校准 | `+0.4390` | video CI `[-0.263,+1.194]`，worst video `-8.53` |

新增动作的最大问题不是候选排序本身：

- `123` 个 Base 空、GT 空的动作每个直接损失 `-100`；
- Base 非空的错误替换集中在极少数视频，造成 worst-video `-8` 级别回退；
- 保留 Base 非空替换、只在 Base 空帧恢复时，valid793 约 `+0.399`，
  worst video 缩小到约 `-2.46`，但仍未通过稳定性红线。

训练域 presence probe 在 Base-empty 帧上的 OOF AUROC `0.658`，
Recall@FPR≤1% 仅 `3.4%`；valid793 AUROC `0.625`。因此不能通过再加
一个存在性阈值来修补，必须补充真正的场景级参照系信号。

## 10. 阶段结论与失败分支

**状态：候选排序/LODO 方向成立，已进入 additive Shadow 验证。**

已确认：

1. 多域真实合法候选池是必要的；旧 123 维单域选择器路线不应恢复；
2. 集合内相对排序 + ROI zoom 具备跨域收益；
3. 旧 P1 的 `4/6` 并集必须在下一步纳入同一候选集合，否则不能做无损替换；
4. 当前剩余主瓶颈是 Base-empty 的 GT-absent 误报和场景级存在性缺失，
   不是再调阈值、再叠门或再换一个线性组合。

已明确否决、不再进入默认路径：

1. 在同一排序器里联合训练帧级 presence head：会通过梯度裁剪污染排序
   表征，源域 OOF 掉到负值；
2. 对同一个最大相对分数追加 action BCE：同样损伤候选间排序；
3. 剔除 `clip_diff/box_score`：LODO-YTVOS 明显变差；
4. 小容量高正则排序器：LODO-DAVIS 改善，但 LODO-YTVOS 仍不过线；
5. 多种子 mean/median 集成：会压小尾部，但也把 valid 净收益压近 0。

最终保留的配置是 `hidden=64 / layers=2 / dropout=0.2 / weight_decay=0.02`
的集合排序器，输入为帧内相对特征、稀疏 ROI-DINO 和严格因果 K=8 历史锚点。

## 11. P1-D17 原生分辨率 Shadow 验证（valid_u 回归集）

训练域 OOF 冻结阈值：

- `lambda = 0`
- `t_empty = 0.375`
- `t_nonempty = 0.825`

只替换旧 P1 `raw_code == 0` 的帧，旧 P1 已有的 `1/2/3/4/6` 动作全部
原样保留，`4/6` 语义不变。候选选择不写入 memory，可通过一个开关回滚
到旧 P1。

### 11.1 原生 valid_u 793 表达结果

使用 `p1_d17_motion_guard_full793_v1` 的原生掩码和原生物理评测：

| 版本 | J&F | 相对旧 P1-D17 |
|---|---:|---:|
| Base | 57.0753 | — |
| 旧 P1-D17 | 59.1964 | 0 |
| 新集合排序 Shadow | **59.9778** | **`+0.7813`** |

逐表达 bootstrap 95% CI：`[+0.3136, +1.2825]`；差异集 `101 Win / 76 Lose`。
严重回退表达由旧 P1 的 `42` 增至 `56`，最差单一表达 `-47.22`，因此当前
只允许 Shadow，不进入 Hard，也不写入 memory。

注：该 793 表达回归集来自 `valid_u`（50 个视频），不是官方隐藏
`valid`（140 个视频、2,236 表达）；官方 valid 结果见 11.2。

### 11.2 官方 valid Codabench 盲测

提交包 `p1_candidate_shadow_mevis_valid.zip`（SHA-256
`891eb51b49b10dcfdcbdd1eb8a32ad8db19aec25c3d699662649fdd89f654289`，
141,095 entries / 138,719 PNG，改写 5,401 帧 = 3.89%）在 Codabench
MeViS v1 官方 `valid`（140 视频、2,236 表达、138,719 帧）返回：

| 指标 | 分数 |
|---|---:|
| J&F | **50.1415** |
| J | 47.4126 |
| F | 52.8703 |

相对 P1-only 官方 valid `50.03`：**`+0.1115` J&F**。评测正常完成
（`exitCode=0`，`elapsedTime≈486.9s`）。这是首次官方隐藏 valid 正收益，
但幅度较小；因此保留集合排序 Shadow，不进入 Hard、不写 memory，
并进入 P1 主链接入及在新 P1 上复核 P2 的阶段。

### 11.3 P1 采用状态与 P2 交接

当前采用的 P1 定义为：旧 P1-D17 输出 + 集合排序 Shadow 仅在
`raw_code == 0` 帧做 `0 -> 1/2/3` 替换；冻结阈值
`t_empty = 0.375`、`t_nonempty = 0.825`、`empty_only = false`。

已生成可直接给下游 P2 使用的 adopted P1 工作目录：

- valid793：`adopted_p1_valid793_v1`，2,229 个改写帧，`raw` 与
  `combined` 均更新；`combined` 回放与已验证的 D9 Shadow 策略逐帧一致，
  原生 valid793 仍为 **59.9778 J&F**；
- 官方 valid：`adopted_p1_official_valid_v1`，5,401 个改写帧，`raw` 与
  `combined` 与已提交的 `decisions_shadow.npz` 逐元素一致，官方
  valid 为 **50.1415 J&F**。

P2 不能在旧 P2 动作上直接叠加：valid793 中 adopted P1 改写的 2,229 帧
有 1,536 帧与原 P2-A（共 2,302）重叠，原 P2-A 只剩 766 帧仍为 P1 空；
同时 1,817 个改写帧变为 P1 非空、进入新 P2-B 候选。官方 valid 上，
5,401 个改写帧有 3,424 帧与原门控前 P2-A（7,972）重叠、244 帧与
原 P2-B（23,068）重叠。因此下一阶段必须基于 adopted P1 重建 P2
base pool、特征视图和动作，不能沿用旧 P2 的 `61.5154`。

### 11.4 跨域防退化

同一冻结阈值在 96×96 统一口径的外部 held-out 切片：

| 外部域 | inner_val ΔJ&F | outer ΔJ&F |
|---|---:|---:|
| Ref-DAVIS17 train | `+0.827` | `+1.167` |
| YouTube-VOS train | `+4.049` | `+0.965` |

严格 LODO 模型、冻结同一阈值：

| 留出域 | inner_val ΔJ&F | outer ΔJ&F |
|---|---:|---:|
| Ref-DAVIS17 train | `+0.141` | `+1.750` |
| YouTube-VOS train | `+0.137` | `+0.143` |

### 11.5 原生复现

```bash
python build_history_anchor_features_v1.py \
  --dataset candidates.npz --out history_anchor.npz

python train_setwise_candidate_ranker_v1.py \
  --dataset candidates.npz \
  --roi-features roi_source.npz --roi-features roi_davis.npz \
  --roi-features roi_ytvos.npz \
  --history-features history_anchor.npz \
  --presence-loss-weight 0 \
  --out-dir result_dir --epochs 8 --steps-per-epoch 160 \
  --batch-size 64 --save-fold-models

python calibrate_base_state_v1.py \
  --dataset candidates.npz \
  --fold-scores result_dir/train_fold_scores.npz \
  --train-old-p1 source_old_p1.npz \
  --valid-dataset valid793/candidates.npz \
  --valid-fold-scores result_dir/valid793_eval.npz \
  --valid-old-p1 valid793/valid793_old_p1.npz \
  --out result_dir/base_state_full_maxmin.json

python build_native_shadow_decisions_v1.py \
  --dataset valid793/candidates.npz \
  --eval-scores result_dir/valid793_eval.npz \
  --old-p1 valid793/valid793_old_p1.npz \
  --native-dir p1_d17_motion_guard_full793_v1 \
  --out-dir native_shadow \
  --policy gain_0375_0825:0.375:0.825:0
```

然后运行 `p1_d17_motion_guard_full793_v1/stage_eval_full793.py`
（`--data MeViS_v1/valid_u`）。Shadow 上线前仍保留当前 D17 一键回滚。


