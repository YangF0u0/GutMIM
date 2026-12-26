# 用户数据预训练与通用下游任务

## 数据边界

丰度格式是 `{sample_id: {feature_id: nonnegative_abundance}}`，taxonomy 格式是
`{feature_id: lineage_string}`。监督标签单独传入 `{sample_id: target}`，标签键必须恰好覆盖该数据集。
分类标签为整数类索引；多标签任务使用等长零一向量；回归任务使用浮点数或等长数值向量。
训练与验证数据分别构造，样本 ID 不允许重叠。使用者还应按 subject 或 cohort 处理相关样本，避免组间泄漏。
软件不自动拆分数据、不按实验名称选择模型，也不从验证集拟合任何先验或统计量。

```python
from gutmim import GutMIMProcessor, GutMIMDataset

processor = GutMIMProcessor.from_pretrained("pretrained/gutmim", max_length=512)
train_data = GutMIMDataset(processor, abundance=train_abundance, taxonomy=taxonomy, labels=train_labels)
validation_data = GutMIMDataset(processor, abundance=validation_abundance, taxonomy=taxonomy, labels=validation_labels)
```

上面的变量由用户提供；训练和验证可以使用各自的 taxonomy 映射，但必须使用相同的冻结资产和预处理约定。
预测数据不需要标签。数据在 batch 中完成解析、top-k、CLR 和 PAD；标签不进入模型输入。

## 继续预训练

```python
from gutmim import GutMIMModel, GutMIMDataset, GutMIMPretrainer, PretrainingConfig

unlabeled_train = GutMIMDataset(processor, abundance=train_abundance, taxonomy=taxonomy)
unlabeled_validation = GutMIMDataset(processor, abundance=validation_abundance, taxonomy=taxonomy)
model = GutMIMModel.from_pretrained("pretrained/gutmim")
trainer = GutMIMPretrainer(model, PretrainingConfig(
    epochs=3, batch_size=8, learning_rate=1e-5,
    weight_decay=0.01, device="cpu", seed=42,
    taxonomy_mask_ratio=0.15, abundance_mask_ratio=0.15,
    taxonomy_loss_weight=1.0, abundance_loss_weight=1.0,
))
history = trainer.fit(unlabeled_train, validation_data=unlabeled_validation,
                      output_dir="artifacts/pretraining")
```

两个目标分别是冻结任务树中的条件路径负对数似然，以及遮罩丰度的 Huber 损失。
每个目标先在样本内对目标 token 求均值，再对有目标的样本求均值；两个目标按指定权重相加后更新一次参数。
taxonomy 遮罩同时隐藏身份、残差、taxonomy 先验和 co-occurrence 先验。
丰度任务保留可见上下文，以可见 token 的均值重新中心化输入和目标，防止原始 CLR 零和性质泄漏目标。
只有一个有效 token 的样本不参与丰度损失，但仍可参与可监督的 taxonomy 损失。

本节的继续预训练接口复用模型包中的冻结参考树、taxonomy/co-occurrence 先验及任务词表。
不在任务词表中的身份可以参与丰度目标，但不会伪造 taxonomy 标签；`history` 明确记录
`taxonomy_supported_tokens`、`taxonomy_unsupported_tokens` 和 `abundance_singleton_samples`。
如果整份数据对启用的目标都没有有效监督，训练会报错。
需要全部资产从用户训练数据构建时，使用 [完整从头预训练](from_scratch.md) 中的 `pretrain_from_scratch` 接口。

## 随机初始化主模型

```python
model = GutMIMModel.from_assets("pretrained/gutmim", seed=42)
trainer = GutMIMPretrainer(model, PretrainingConfig(epochs=3, batch_size=8))
```

这里随机初始化可训练主模型，冻结资产保持不变；不载入预训练主模型权重。
如需修改隐藏维度、层数、注意力头数和 dropout，可传入 `config=GutMIMConfig(...)`。
六级分类类别数、先验维度及序列预算必须满足所提供资产的契约。
需要更短输入时，用 processor 的 `max_length` 设置。

## 二分类、多分类和多标签分类

```python
from gutmim import GutMIMForClassification, GutMIMTrainer, TrainingConfig

model = GutMIMForClassification.from_pretrained(
    "pretrained/gutmim", num_classes=2,
    freeze_backbone=False, pooling="mean",
    head_hidden_dim=None, head_dropout=0.1, seed=42,
)
trainer = GutMIMTrainer(model, TrainingConfig(
    epochs=5, batch_size=8, learning_rate=1e-5, device="cpu",
), class_weights=None)
history = trainer.fit(train_data, validation_data=validation_data,
                      output_dir="artifacts/classifier")
prediction = trainer.predict(validation_data)
probabilities = prediction["probabilities"]
classes = prediction["predictions"]
sample_ids = prediction["sample_ids"]
```

`num_classes=2` 为二分类，更大值为多分类，使用交叉熵。
`freeze_backbone=True` 只训练任务头，骨干保持 eval 模式；否则允许梯度更新骨干。
`head_hidden_dim=None` 使用线性头，指定正整数时使用一层隐藏层的 MLP。
`pooling` 支持排除 PAD 的 mean 或 max。

多标签任务用 `multilabel=True`，标签长度为 `num_classes`，使用带 logits 的二元交叉熵。
可在 trainer 中传入 `positive_weights`；预测时用 `trainer.predict(data, threshold=0.5)` 调整阈值。
`class_weights` 仅用于单标签分类，`positive_weights` 仅用于多标签分类。
分类输出为数值类索引，类名到索引的对应关系由用户明确管理。

## 单目标和多目标回归

```python
from gutmim import GutMIMForRegression

regression_train = GutMIMDataset(processor, abundance=train_abundance, taxonomy=taxonomy, labels=train_values)
regression_validation = GutMIMDataset(processor, abundance=validation_abundance, taxonomy=taxonomy, labels=validation_values)
model = GutMIMForRegression.from_pretrained(
    "pretrained/gutmim", num_targets=1, freeze_backbone=False, head_dropout=0.1,
)
trainer = GutMIMTrainer(model, TrainingConfig(epochs=5, batch_size=8),
                       regression_loss="huber", huber_delta=1.0)
trainer.fit(regression_train, validation_data=regression_validation,
            output_dir="artifacts/regressor")
values = trainer.predict(regression_validation)["predictions"]
```

`num_targets=1` 支持标量目标，更大值需要相应长度的目标向量。
损失可选 `mse` 或 `huber`，评估返回 MAE 和 MSE；不自动标准化目标。
若需标准化，由用户仅在训练集拟合变换，并在应用预测时自行逆变换。

## 可选训练参数

| 参数 | 默认值 | 用途 |
|---|---|---|
| `epochs` | `3` | 最大训练轮数 |
| `batch_size` | `16` | 每批样本数 |
| `learning_rate` | `1e-5` | AdamW 学习率 |
| `weight_decay` | `0.01` | AdamW weight decay |
| `gradient_clip` | `1.0` | 梯度范数上限；`None` 关闭 |
| `seed` | `42` | 训练、打乱和遮罩随机种子 |
| `device` | `cpu` | 训练设备，可指定 CUDA |
| `num_workers` | `0` | DataLoader worker 数量 |
| `max_steps` | `None` | 可选优化步数上限，适用于短程检查 |
| `patience` | `None` | 验证损失连续不改善的轮数；需提供验证集 |

预训练另有 `taxonomy_mask_ratio`、`abundance_mask_ratio`、`taxonomy_loss_weight`、
`abundance_loss_weight` 和 `huber_delta`。将某个损失权重设为零即可关闭该目标。
初始化种子可在任务模型或 `from_assets` 中单独指定。
训练使用显式种子；跨硬件完全逐位一致不作为保证。

## 保存、加载与验证

`fit(..., output_dir=...)` 写入稳定命名的 `model/`、`training_config.json` 和 `history.json`。
目标目录必须不存在，避免覆盖用户已有模型。
提供验证集时返回并保存验证损失最小的模型，否则保存最后训练状态。
验证遮罩在每次评估时固定，验证样本不参与参数更新。

```python
pretrained = GutMIMModel.from_pretrained("artifacts/pretraining/model")
classifier = GutMIMForClassification.from_finetuned("artifacts/classifier/model")
regressor = GutMIMForRegression.from_finetuned("artifacts/regressor/model")
```

加载这些权重可以开始新的训练，但当前不恢复 AdamW 状态、数据迭代位置或随机状态。
`evaluate` 的分类指标为 accuracy，多标签指标为逐标签 accuracy，回归指标为 MAE/MSE。
这些是通用接口，不包含特定疾病、队列或论文实验的业务流程。

## 命令行运行

```bash
gutmim-train classification --model pretrained/gutmim \
  --train-abundance inputs/train_abundance.json --train-taxonomy inputs/taxonomy.json \
  --train-labels inputs/train_labels.json --num-classes 2 \
  --output artifacts/classifier --epochs 3 --batch-size 8 --learning-rate 0.00001

gutmim-train pretrain --model pretrained/gutmim \
  --train-abundance inputs/train_abundance.json --train-taxonomy inputs/taxonomy.json \
  --output artifacts/pretraining --initialization pretrained \
  --epochs 3 --batch-size 8 --taxonomy-mask-ratio 0.15 --abundance-mask-ratio 0.15

gutmim-train regression --model pretrained/gutmim \
  --train-abundance inputs/train_abundance.json --train-taxonomy inputs/taxonomy.json \
  --train-labels inputs/train_targets.json --num-targets 1 \
  --output artifacts/regressor --regression-loss huber --huber-delta 1.0
```

输入文件由用户提供，相对路径按当前工作目录解释。使用 `--device cpu` 或 `--device cuda` 选择设备。
验证集需要一起提供 `--validation-abundance`、`--validation-taxonomy` 以及监督任务的 `--validation-labels`。
多标签分类添加 `--multilabel`；仅训练任务头添加 `--freeze-backbone`。
`--initialization random` 使用已有词表和先验随机初始化骨干；完全从头预训练参见 [从头预训练](from_scratch.md)。
运行 `gutmim-train <command> --help` 查看该命令的全部选项，无需创建运行配置文件。
