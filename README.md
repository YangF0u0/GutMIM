# GutMIM

GutMIM 提供肠道微生物群的表征提取、遮罩重建、用户数据预训练，以及通用分类和回归微调接口。本仓库提供真实预训练权重与冻结先验。

## 安装与权重

先安装 Python、Git 和 Git LFS，克隆本仓库并进入仓库目录，然后执行：

```bash
git lfs install
git lfs pull
python -m pip install .
```

完整模型位于 [`pretrained/gutmim/`](pretrained/gutmim/)，其中的大文件由 Git LFS 管理。
模型加载需要该目录中的全部文件，仅下载 `model.pt` 不足以运行。
普通推理不会自动选择模型、下载训练数据或重新拟合先验。

## 提取表征

输入是两个字典：样本到非负丰度的映射，以及特征到 taxonomy 字符串的映射。
taxonomy 使用从 domain 到 genus 的六级分类；species 注释不参与模型输入。

```python
import torch
from gutmim import GutMIMModel, GutMIMProcessor

model_dir = "pretrained/gutmim"
processor = GutMIMProcessor.from_pretrained(model_dir)
model = GutMIMModel.from_pretrained(model_dir, device="cpu")

batch = processor(
    abundance={"sample_a": {"feature_a": 3.0, "feature_b": 1.0}},
    taxonomy={
        "feature_a": "d__Bacteria;p__Firmicutes;c__Clostridia;o__Eubacteriales;f__Lachnospiraceae;g__Blautia",
        "feature_b": "d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Bacteroides",
    },
)
with torch.inference_mode():
    token_output = model.encode(batch.model_inputs)
    sample_embeddings = model.encode(batch.model_inputs, pooling="mean")

print(token_output["hidden_states"].shape)  # 样本数、序列长度、表征维度
print(sample_embeddings.shape)             # 样本数、表征维度
```

`batch.sample_ids` 和 `batch.token_keys` 保存输出对应关系；`batch.audit` 保存 taxonomy 解析记录。
使用 GPU 时将加载参数改为 `device="cuda"`，并执行 `batch = batch.to("cuda")`。
样本级聚合需要显式指定 `pooling="mean"`；PAD 不参与聚合。

## 遮罩重建

```python
mask = torch.zeros_like(batch.model_inputs["input_mask"])
mask[0, 0] = True
reconstruction = model.reconstruct(
    batch.model_inputs,
    abundance_mask=mask,
    taxonomy_mask=mask,
    top_k=5,
)
print(reconstruction["abundance_clr"])
print(reconstruction["taxonomy_paths"])
```

丰度预测处于 CLR 空间，不是原始丰度。taxonomy 输出为任务树节点路径、可信深度和 log score，
节点对应关系见模型包的 `assets/vocabulary.json`。疾病预测还需要相应的已训练任务头。

## 命令行

将上述两个输入字典分别保存为 JSON 后执行：

```bash
gutmim --model pretrained/gutmim --abundance abundance.json --taxonomy taxonomy.json --pooling mean --output embeddings.json
```

输出文件不会覆盖已有文件。


## 完整从头预训练

`pretrain_from_scratch(...)` 可以仅凭用户训练丰度与 taxonomy 构建参考树、词表、taxonomy 先验、co-occurrence 先验，并随机初始化主模型完成预训练；不需要下载已有模型。
验证集只用于评估和选模，不参与资产构建。

```python
from gutmim import pretrain_from_scratch, ScratchConfig, PretrainingConfig
result = pretrain_from_scratch(
    train_abundance=train_abundance, taxonomy=taxonomy,
    validation_abundance=validation_abundance,
    output_dir="artifacts/scratch_training",
    scratch_config=ScratchConfig(taxonomy_steps=2000),
    training_config=PretrainingConfig(epochs=3, batch_size=8),
)
```

仅从头预训练时可以跳过已发布权重的下载，直接安装源码软件包。
完整参数、产物和数据约束见 [从头预训练说明](docs/from_scratch.md)。
命令行：`gutmim-train --config examples/train_from_scratch.json`，此配置不需要 `model_dir`。
31 项测试与独立从头训练的结果见 [验证报告](validation/from_scratch.json)。

## 用户数据预训练与下游微调

先用用户提供的丰度、taxonomy 和可选标签建立数据集：

```python
from gutmim import GutMIMDataset
train_data = GutMIMDataset(processor, abundance=train_abundance, taxonomy=taxonomy)
```

继续预训练使用 `GutMIMPretrainer(model, PretrainingConfig(...)).fit(train_data)`；
也可用 `GutMIMModel.from_assets(model_dir, seed=42)` 随机初始化主模型后训练，冻结先验和词表保持不变。

下游任务使用 `GutMIMForClassification.from_pretrained(model_dir, num_classes=2)` 或
`GutMIMForRegression.from_pretrained(model_dir, num_targets=1)`，用带标签的 `GutMIMDataset`
配合 `GutMIMTrainer` 训练。支持二分类、多分类、多标签分类，以及单目标和多目标回归。

可配置轮数、batch size、学习率、weight decay、设备、随机种子、遮罩比例、损失权重、
类别/目标数量、任务头结构、dropout，以及是否冻结骨干。验证集由用户显式提供。

完整示例与参数说明见 [训练接口文档](docs/training.md)。
17 项测试及五条短程训练链路的验证结果见 [训练验证报告](validation/training.json)。
命令行可用 `gutmim-train --config examples/train_classification.json`；示例中的数据文件需由用户提供。

## Keystoneness 模式

使用 `GutMIMKeystoneness` 计算每个样本的模型内 K 评分、候选排序，以及 taxonomy、co-occurrence、abundance 三分支分配。

```python
from gutmim import GutMIMKeystoneness
analyzer = GutMIMKeystoneness.from_pretrained("pretrained/gutmim", batch_size=4)
result = analyzer.score(abundance=abundance, taxonomy=taxonomy)
top_candidates = result.aggregate(rank="genus").rank(top_k=20)
result.save("keystoneness.json")
```

命令行使用 `gutmim --mode keystoneness --model pretrained/gutmim --abundance abundance.json --taxonomy taxonomy.json --output keystoneness.json`。
每样本 K 归一化为一，三分支 `C = K × gate` 且加和等于 K。K 用于模型内候选识别，生态学因果解释需要进一步验证。
参数、分解定义和聚合规则见 [Keystoneness 说明](docs/keystoneness.md)。
25 项测试及真实权重公式一致性检查的结果见 [Keystoneness 验证报告](validation/keystoneness.json)。

## 已完成的初步验证

已在计算节点完成软件安装、合成输入契约测试、真实权重严格加载、表征提取、PAD 隔离、遮罩重建、
模型搬移后的保存加载，以及导出模型与原始预训练模型的输出一致性检查。
具体形状、内容哈希和数值误差见 [`validation/inference.json`](validation/inference.json)。

验证使用合成丰度与冻结训练词表中的 taxonomy 身份，确认软件推理链路和模型导出正确性；
它不代表独立测试集上的疾病预测或生物学性能评估。
模型包不包含优化器状态、训练样本、服务器路径或私人配置。

自行导出模型或复验时，请参考 [模型包说明](docs/model_bundle.md) 和 `slurm/` 中的脚本。
