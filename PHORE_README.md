# 在原 DiffGui 上接入药效团联合扩散

训练入口仍为 `scripts/train.py`，模型仍为 `models/model.py::DiffGui`，骨干仍为
`models/egnn.py::EgnnNet`。代码不依赖 `APLiDiff/`。原配体嵌入、消息更新、坐标更新公式、
离散扩散、键预测头和损失保持原实现；EGNN 仅新增可选坐标更新掩码。

## 开关与兼容性

`configs/train/phore.yml` 开启 `model.phore.enabled`。原 `train.yml` 不开启此分支，
不会创建新参数或多消耗随机数。原模型参数名称和形状保持一致；联合模型加载原基线权重时，
只允许缺少 `phore_*` 参数。新增药效团参数需要训练。联合检查点不能反向严格加载到未扩展的旧代码。

配体原子词表及原离散终点先验保持 DiffGui 的实现，本次没有增加独立配体 MASK 类别。
原 CFG 中配体类别输出的组合公式也保持不变。此前独立 `APLiDiff/` 实验不作为当前训练路径。

## 数据与训练

在 `DiffGui/` 目录运行。环境需要原 DiffGui 的 PyTorch、PyG、torch-scatter、torch-cluster、
RDKit、LMDB、SciPy、scikit-learn、EasyDict、PyYAML、TensorBoard 等依赖。
本地 CPU 验证环境为 `.runtime/diffgui/`：PyTorch 2.5.1+cpu、PyG 2.6.1，
torch-scatter/torch-cluster 使用匹配 PyTorch 2.5 的 CPU wheels。

原划分的整数索引必须通过对应的旧 LMDB 映射到样本 ID；不能直接当作新 LMDB 行号：

```bash
python scripts/import_phore_split.py --baseline-split /path/to/original_split.pt --baseline-lmdb /path/to/original.lmdb --lmdb ../outputs/full_ancphore_affinity/PDBbind_v2020_pocket10_ancphore_affinity.lmdb --output data/phore_split_ids.json
python scripts/train.py --config configs/train/phore.yml --device cuda:0 --logdir logs
```

也可提供 `{"train": ["样本ID"], "val": ["样本ID"], "test": ["样本ID"]}` JSON。
必须保持基线划分；仓库没有自动创建正式划分。映射工具另存缺失样本报告。
从原基线初始化时配置 `train.prev_model: true` 和 `train.prev_ckpt`；
从联合检查点继续训练时配置 `train.resume: true` 和完整的 `train.resume_ckpt` 路径。
恢复会检查训练划分、数据指纹及数量先验一致性。

LMDB 只读。训练每次读取均匀无放回选择 `min(K,6)` 个功能药效团；验证按样本 ID 和种子
固定子集。原蛋白、配体特征继续由 `FeatureComplex` 生成；药效团随两者一起旋转，
验证关闭旋转。EX 不进入模型；原 `phore.yml` 不读取方向，新的 `phore_direction.yml` 使用下文所述方向分支。超出原配体元素词表的样本明确报错，不映射为氢。

训练集的原始 K 先截为 `min(K,6)`，再与口袋重原子数 M 建直方图，双轴高斯平滑
（sigma=1，半径4），加 1e-3 后令 K=0 概率为零并归一化。
先验存入日志目录 `phore_count_prior.npz` 及检查点 `phore_prior`，包含训练 ID 和 LMDB SHA256。
超范围或无局部支持的口袋报错，不做回退；采样可显式指定 K∈[1,6]。

## 图与扩散

- 原 R–L/R–R 图、配体候选键及其更新公式保留。
- 每个药效团接收最近32个蛋白原子的消息；每个配体原子接收最近 `min(6,K)` 个药效团消息；
  `model.phore.bidirectional: true` 时每个药效团还接收最近 `ligand_to_phore_k`（默认16）个配体原子的消息
  （关系编号 2，药效团↔配体双向直连）。无直连边时，药效团位置仍会经被配体更新过的蛋白节点状态间接依赖配体，
  但药效团的隐藏状态与类型预测不依赖配体。旧检查点的配置没有该字段，按单向（关系嵌入2项）加载；
  双向模型的关系嵌入为3项，两者不能互相严格加载。
  原 EGNN 的边第一行是接收端。新增边只用当前噪声坐标构建，不跨样本。
- K≤6 时配体接收全部保留药效团，这是数量上限与邻居数共同导致的结果。
- 蛋白坐标固定，配体与药效团坐标由同一个原 EGNN 更新。
- 药效团类型按 `MB,HD,AR,PO,HA,HY,NE,CV,CR,XB` 编码为 `one_hot/4`，
  用连续高斯扩散；采样从10维标准高斯开始，最终 `argmax(4h)`。
- 位置以蛋白算术中心为共同原点，药效团从单位高斯初始化，不单独中心化。
- 药效团位置和类型使用原 `advance_schedule` 的扩展 `S(u**gamma)`，默认 gamma=1.5；
  gamma=1 是相同调度对照。原配体调度不变，两者同一时间步联合前向。

新增损失默认权重1，可用 `model.phore.loss_weight` 修改。t>0 将 x0 误差换算为 epsilon
误差，每样本将位置3维与类型10维平方误差之和除以 `2×13×K`，再对样本平均；
索引 t=0 使用同样归一化的干净目标重建误差。这是简化去噪目标，不是完整 CMD-GEN ELBO。

验证写入 `phore_recovery.jsonl`：样本 ID、训练迭代、噪声时间步、药效团位置/类型 MSE、
类型准确率和配体位置 MSE。这些记录可分析恢复误差的关系；生成收益需要正式对照实验。

## 采样

继续使用原 `scripts/sample.py`，把原采样 YAML 的 `model.checkpoint` 指向联合训练检查点，
并保持 `model.gen_mode: denovo`。默认从检查点数量先验采样；可增加 `sample.phore_k: 6`
显式指定数量。原分子重建、Vina 流程及其外部依赖仍然适用。

```bash
python scripts/sample.py --config configs/sample/phore.yml --device cuda:0 --outdir outputs
```

采样 YAML 必须填写实际检查点和目标口袋路径。联合输出额外包含药效团位置、类型及完整轨迹；
原配体 `pred/traj` 格式保持不变。每批原始联合预测保存在 `joint_raw/*.pt`，
即使后续分子重建失败也保留；成功分子信息含对应的 `phore`。
当前联合分支不支持片段生成，调用会明确报错。

## 药效团约束生成与分子优化

仍使用 `scripts/sample.py`，配置模板为 `configs/sample/phore_optimize.yml`；不设置下列字段时走上面的 de novo 路径，行为不变。

```bash
python scripts/sample.py --config configs/sample/phore_optimize.yml --device cuda:0 --outdir outputs
```

| 字段 | 含义 |
| --- | --- |
| `sample.phore_input` | 输入药效团 JSON：`[{"type": "HD", "pos": [x, y, z]}, ...]`，1–6 个，坐标与口袋 PDB 同一坐标系；类型取 `MB,HD,AR,PO,HA,HY,NE,CV,CR,XB`。示例见 `sample/3ztx_example_phore.json`。要求联合检查点 |
| `sample.t_start` | 设置后进入**分子优化**：`model.ligand` 的参考配体（原子、坐标、键）加噪到第 `t_start` 步（0 … T−1），只执行 `t_start+1` 步去噪；原子数取参考配体，`sample_method` 自动设为 `ref`。不设则为**约束生成**，配体从纯噪声开始，原子数从先验抽取 |
| `sample.t_phore` | 药效团起始噪声步，默认等于起始步，不得大于它 |
| `sample.phore_freeze` | `true` 时每一步把输入药效团重新前向加噪到当前步（变体 C） |

三种输入变体：

- A 调度一致：只设 `t_start`（`t_phore` 缺省，`phore_freeze: false`），药效团按同一步加噪后自由更新。
- B 低噪声输入：`t_phore < t_start`，药效团起点噪声更低，随后自由更新。
- C 持续钳制：`phore_freeze: true`。输出的 `phore.pos/type` 为输入本身，模型最后一步的估计另存为 `pred_pos/pred_type`。

对应 `DiffGui.sample(..., start=..., phore_start=...)`：`start` 含 `t_start`、参考配体坐标、原子类型索引和半边类型；`phore_start` 含药效团坐标、类型索引、`batch`、`t_phore`、`freeze`。未启用药效团的基线模型也可用 `start` 做配体精修。K 取输入药效团数量，绕过数量先验。

本地 NumPy 2 下解析参考配体需要 `utils/data.py`、`utils/parser.py` 中的 `np.int`/`np.long`/`np.bool` 别名改为 `np.int64`/`bool`（已改，Linux 行为不变）。
如只需验证扩散采样和导出原始张量，设置 `sample.raw_only: true`；该模式不调用
分子重建、性质评分或 Vina，也不把原始预测计作有效分子。

## 验证

```bash
python -m unittest discover -s tests -p "test_*.py"
```

25 项测试已通过（含双向边的 4 项：边方向与跨图隔离、单向/双向对药效团类型预测的依赖、旧检查点兼容、双向训练与采样；约束生成与分子优化的 11 项：步数、固定药效团原样输出、低噪声变体、非法参数、默认采样逐值不变、输入文件解析），覆盖基线 CFG/训练模式回归、权重兼容、原 EGNN 联合反传与采样、
边方向、差异化调度、固定蛋白坐标、旋转/平移等变性和只读数据子集。
另与修改前保存的原模型比较：关闭药效团时，权重、损失、预测及采样轨迹逐值完全一致。

真实 LMDB 已通过原 `train.py` 完成2步训练、验证、恢复至第3步，并通过原 `sample.py`
生成两组原始联合预测。检查使用32维小模型、2个 EGNN block、4步扩散；临时划分与产物位于
`.runtime/diffgui-inplace-smoke/`，不属于正式划分。未执行分子重建/Vina、GPU 或正式质量实验。
CPU 小模型运行检查不能代表正式训练或分子生成质量。


## 方向联合扩散（默认启用）

`configs/train/phore.yml` 已默认同步联合生成药效团中心、类型、方向向量与方向有效性（原独立 `phore_direction.yml` 与可选开关已移除）：

```yaml
model:
  phore:
    enabled: true
    gamma: 1.5
    loss_weight: 1.0
    direction_loss_weight: 1.0
    valid_loss_weight: 1.0
```

关闭 `model.phore.enabled`（原 `train.yml`）时，仍不创建任何 `phore_*` 参数或额外消耗随机数。

### 数据与标签约定

读取原 LMDB 的 `phore_direction[K,3]` 和 `phore_has_direction[K]`，
与位置、类型采用同一子集索引。方向随旋转增强旋转，但不随坐标中心化平移。
开启分支时缺失标签、非有限值、非单位有效方向或非零无效方向明确报错，不用零值冒充缺失标签。

方向沿用数据构建器的 **unit(endpoint-centre)** 约定，无方向存零向量。
只读扫描当前精确亲和力 LMDB 的 18,637 条记录，字段均存在且满足上述数值约束。
本版本按标注处理有向极向量，**没有将 AR 等类型改成正负等价轴，也没有声称已验证其物理语义**。

### 网络与扩散

- 方向向量采用三维高斯扩散，与药效团位置/类型共用 `S(u**gamma)`；
  有效性采用两类离散扩散，终点先验为均匀分布，使用同一 beta 数组。
- 去噪期间不对带噪方向强制归一化。训练和采样的消息输入均为当前带噪方向及有效性，
  真实方向/有效性仅用于加噪和监督，不向配体提供干净标签。
- `models/phore_direction.py` 借鉴 PhoreGen 的三个点积：方向–方向及两端方向–相对位置。
  配体局部向量为当前原子到最近至多三个同样本其他原子中心的向量，单原子时置零。
  加入两端有效性和节点角色后，经 MLP 加到药效团↔配体边特征。
  每个 EGNN block 使用更新后的坐标重算这些特征，原空间邻接仍在一次前向内保持不变。
- 等变方向头为当前方向的标量倍数，加上药效团接收边相对位置向量的加权平均。
  系数仅依赖标量隐藏状态与距离；有效性使用二分类标量头。
  不将方向 XYZ 当作普通标量节点特征。
- 新增 `loss_direction` 和 `loss_direction_valid`，不改原位置/类型 `/26` 损失。
  方向采用 x0 参数化的噪声回归，t=0 为重建误差；在每图内平衡有方向与无方向两组，
  然后按图平均。有效性使用离散扩散的 KL/末步重建目标，并按图平均。
  默认两个新增权重均为 1，不是完整联合 ELBO。

### 采样与接口

普通联合采样自动从三维高斯和二类先验初始化方向，无需真实标签。
返回 `phore.direction`（单位向量或零）、`phore.has_direction`，
以及 `direction_raw`、`direction_logits`、`direction_traj`、`validity_traj`。
轨迹是带噪状态，不是逐步单位方向。最终有效性预测为无方向或向量退化时，方向置零。
完整原始结果仍存入 `joint_raw`，重建分子的 `phore` 中也导出方向字段。

使用方向检查点做输入药效团约束生成时，每条 JSON 必须显式包含方向与有效性：

```json
[
  {"type":"HD","pos":[1,2,3],"direction":[1,0,0],"has_direction":true},
  {"type":"HY","pos":[2,2,3],"direction":[0,0,0],"has_direction":false}
]
```

方向是向量，不是端点；向量与口袋 PDB 处于同一朝向。
API 的 `phore_start` 对应字段为 `direction`、`has_direction`。
`t_phore` 同时控制位置、类型、方向和有效性的初始噪声。
`freeze:true` 每步按当前噪声重钳制四项，最终方向及有效性原样输出；
模型自由预测另存 `pred_direction`、`pred_has_direction`。
旧无方向检查点继续接受原来的位置/类型 JSON。

验证 JSONL 新增每图方向 MSE、有效方向的余弦误差、有效性准确率及有效方向数。
没有有效方向时，余弦误差导出为 null，避免把缺失误当成零误差。

### 兼容性、检查与回滚

旧联合检查点可通过 `train.prev_model` 初始化新配置，新增的
`phore_direction_net.*` 和 `phore_valid_transition.*` 参数需要训练。
不能用旧优化器状态直接 `resume` 到方向模型。方向检查点采样会从其配置自动恢复分支。
从新分支切回原无方向流程时，使用原配置及原检查点，不把方向权重严格加载进旧模型。

代码级测试命令（在 DiffGui 目录）：

```bash
python -m unittest discover -s tests -p "test_*.py"
```

本次 35 项测试通过（原 25 项 + 新增 10 项），覆盖损失反传、全有/全无方向、
旋转等变/平移不变、固定蛋白、跨图隔离、方向对配体预测的影响、CFG 与非属性模式、
方向采样/钳制、输入校验、数据子集/批次、单原子邻域及关闭方向后的逐值一致性。
仅使用合成小张量做代码检查，没有启动正式训练、对接或生成质量实验；
因此不代表方向准确性或生成收益已验证。

本次修改前备份：`../.runtime/direction-backup-20261120-205033/`，目录结构与仓库一致。
如需回滚，将其中对应原文件复制回原路径；新增文件为
`models/phore_direction.py`、`configs/train/phore_direction.yml`、`tests/test_phore_direction.py`，
回滚时另行移走这三个文件即可。不涉及 LMDB 改写。
