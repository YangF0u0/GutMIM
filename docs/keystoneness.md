# Keystoneness 识别与来源分解

本模式复用模型的有效 Performer 注意力和实际门控输出，对每个样本给出模型内重要性 K、候选排序及三分支分配 C。
输入仍是样本丰度与 taxonomy 字典，无需疾病标签。

## 定义

对有效 token 集合 V，先计算每层每头的有效 Performer 注意力 A，再计算接收注意力质量：

```text
mass(j) = mean_over_layers_and_heads(sum_over_i_in_V A(i, j))
K(j) = mass(j) / sum_over_j_in_V mass(j)
C_branch(j) = K(j) * gate_branch(j)
```

默认平均所有层与所有头；PAD 不参与 query 汇总、key 权重或归一化。
每个样本的 K 之和为一，每个 token 的三个 C 之和等于其 K。
分支名称固定为 cooccurrence、taxonomy、abundance，按名字读取实际门控，不依赖分支数组位置。
C 是 K 的门控加权分配，不能单独解释为独立因果效应。K 提供模型内候选重要性，不能替代生态学因果验证。

## Python

```python
from gutmim import GutMIMKeystoneness

analyzer = GutMIMKeystoneness.from_pretrained(
    "pretrained/gutmim", device="cpu", batch_size=4,
    layers=None, max_length=512,
)
result = analyzer.score(abundance=abundance, taxonomy=taxonomy)
top_candidates = result.rank(top_k=20)
genus_result = result.aggregate(rank="genus")
genus_candidates = genus_result.rank(top_k=20)
result.save("keystoneness.json")
genus_result.save("genus_keystoneness.json", top_k=20)
```

`abundance` 与 `taxonomy` 是用户字典，格式与推理接口相同。
对内存中已有的模型和 processor，可直接构造 `GutMIMKeystoneness(model, processor, ...)`。
支持基础模型，以及软件分类/回归任务模型的骨干。模型与 processor 的冻结资产必须匹配。
若从任务模型目录加载，请显式指定 `model_kind="classification"` 或 `model_kind="regression"`。
分析使用 eval 和 inference mode，结束后恢复原有模块模式及 attention forward，参数和梯度开关保持不变。
对任务模型计算的是其骨干的 K，不输出某一疾病类别或回归目标专属的解释。

## 参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `batch_size` | `4` | 每批样本数 |
| `device` | `cpu` | 从模型包加载时选择设备 |
| `layers` | `None` | 使用全部层；`[-1]` 只用末层，或给出不重复的层索引 |
| `max_length` | 模型包预算 | 允许缩短输入，不能超过模型预算 |
| `top_k` | `None` | 排序/保存时保留每样本的前若干项；不改变原始 K |
| `rank` | `genus` | 聚合目标，可选 domain 到 genus 的六级分类 |

选择部分层时会改变重要性定义，结果元数据会记录具体层名。
有效注意力矩阵在分析时显式构造，内存随 batch size、注意力头数和序列长度平方增长；长序列时可调小 batch size。
本模式要求完整三分支模型，不混用分支消融设置。

## 输出与聚合

每行含 `sample_id`、`taxon_key`、模型内位置、K、三个实际 `gate_*` 和三个 `C_*`，
并记录参考路径、参考先验/残差/co-occurrence 的可用 token 数量。
三分支始终使用模型给出的实际门控，不因某个先验缺失而重新分配分支权重。

分类聚合按完整祖先路径对应的参考节点身份进行，将各成员的 K 和 C 分别求和，
不合并不同祖先路径下同名的属；无法解析到目标层级的身份保留为独立 unresolved 项。
聚合后的 `gate_*` 为 C/K，即以 K 加权的门控均值。

`sample_audit` 记录正丰度特征数、canonical 身份数、实际入模数及因 top-k 未评分的数量。
未入模身份不获得虚构的零分。Top-k 是已入模 token 中的候选排序，不保证覆盖全部原始菌群。
保存 Top-k 结果时保留完整评分的审计，所保留行的 K 之和可以小于一，不重新归一化。
输出文件必须不存在，避免覆盖用户已有结果。

## 命令行

```bash
gutmim --mode keystoneness --model pretrained/gutmim --abundance abundance.json --taxonomy taxonomy.json --output keystoneness.json --batch-size 4 --top-k 20
```

加上 `--rank genus` 可输出属级结果，`--layers -1` 可选择末层。
基础表征模式仍使用 `--pooling token` 或 `--pooling mean`。

## 验证

`slurm/validate_keystoneness.slurm` 检查源实现的 K/C 公式一致性、归一化、PAD/批量不变性、
分类汇总、hook 与模式恢复、JSON、命令行和任务模型包加载。比较所需的研究源码路径通过环境变量传入，
不记录到公开报告。验证使用合成丰度，不复现特定疾病队列的筛选、统计或绘图流程。

已完成的真实权重检查见 [验证报告](../validation/keystoneness.json)：25 项测试通过，两个合成样本上 K 与源实现的最大差异为零，已发布权重保持不变。
