# 从用户数据完整从头预训练

此模式仅需要训练丰度和 taxonomy，不需要模型目录、已发布权重、SILVA 数据库或既有先验文件。
依次从训练数据构建参考树和任务词表、学习 taxonomy 树距离嵌入、计算未截断训练 presence 的稀疏 PPMI/SVD 共现先验，
然后随机初始化并训练主模型，导出可独立加载的完整推理包。

```python
from gutmim import ScratchConfig, PretrainingConfig, pretrain_from_scratch

result = pretrain_from_scratch(
    train_abundance=train_abundance,
    taxonomy=taxonomy,
    validation_abundance=validation_abundance,
    validation_taxonomy=validation_taxonomy,
    output_dir="artifacts/scratch_training",
    scratch_config=ScratchConfig(
        max_length=512, seed=42,
        taxonomy_steps=2000, taxonomy_batch_size=1024,
        cooccurrence_min_prevalence=2, cooccurrence_support=1.0,
    ),
    training_config=PretrainingConfig(
        epochs=3, batch_size=8, learning_rate=1e-4, device="cpu",
        taxonomy_mask_ratio=0.15, abundance_mask_ratio=0.15,
    ),
    model_kwargs={"d_model":512, "num_layers":6, "num_heads":8},
)
model, processor = result.model, result.processor
print(result.model_dir)
```

用户变量格式与其他接口一致：丰度为样本到特征丰度的字典，taxonomy 为特征到分类字符串的字典。
训练和验证样本 ID 必须互斥。验证可省略；省略时保存最后训练状态，否则按验证损失选模。
`validation_taxonomy` 省略时共用 taxonomy 映射；即使共用映射，构建器也仅读取训练集中正丰度特征对应的分类。

## 数据与身份边界

模型使用 domain 到 genus 的六级分类，训练数据至少包含一条完整路径，其余特征允许可信的部分前缀。
不补造缺失的分类层级。重复的相同 canonical 路径在样本内求和，不同可信深度保持独立。
用户树使用 `reference:` 身份命名空间；不会将用户提供的分类树声称为 SILVA 数据库。
`taxonomy_source="SILVA"` 表示 `d__...;p__...` 形式的输入语法，另支持 HMC 语法。
用户树使用标准化后的精确路径，不自动应用 SILVA 同义词或近似拼写匹配。

参考树、身份注册表、残差映射、任务树、共现词表和两类先验全部由训练数据决定。
共现按每个样本的正丰度 presence 计算，使用未做 top-k 截断的训练菌群，保留样本边界。
未达到 prevalence/support 或没有正 PPMI 边的共现项明确标为不可用，不生成虚构关系。
验证和后续推理中的新身份不会扩展这些资产；使用已确认祖先先验，并记录无法监督的 taxonomy token。

## 可选参数

`ScratchConfig` 控制输入语法、最大 token 数、CLR epsilon、构建种子，以及 taxonomy 的步数、pair batch、
学习率、评估间隔、patience、min_delta 和固定内部验证 pair 数。
taxonomy 内部验证 pair 全部来自训练树，不读取用户验证样本。
共现参数包括 `cooccurrence_min_prevalence`、`cooccurrence_support`、`cooccurrence_svd_iterations` 和 oversampling。
两类先验维度遵循当前模型结构，固定为 128。
稀疏乘法及低秩 SVD 使用已有 PyTorch 依赖，不要求额外安装资产构建库。
先验构建在 CPU 上执行，主模型训练设备由 `PretrainingConfig.device` 指定。

`model_kwargs` 支持主模型宽度、层数、注意力头数、FFN、dropout 和门控参数；类别数由训练树推导，
最大长度由 `ScratchConfig` 指定。优化器、遮罩和损失权重等参数见 [训练文档](training.md)。
新输出目录必须不存在。当前支持从已保存权重开启新训练，不提供优化器状态的精确断点恢复。

## 产物

```text
scratch_training/
├── initialization/       # 新构建资产与随机主模型，不依赖外部模型
├── asset_build.json      # 构建参数、训练计数和先验拟合摘要
└── training/
    ├── model/           # 独立推理包，含权重、先验、词表和哈希清单
    ├── training_config.json
    └── history.json
```

最终 `training/model/` 可复制到别的机器，使用 `GutMIMModel.from_pretrained` 和
`GutMIMProcessor.from_pretrained` 加载。也可直接用于分类、回归微调和 Keystoneness 模式。
用户原始丰度、样本标签和本机输入路径不会被复制进最终推理包。
如需只构建资产和随机主模型，可使用 `build_scratch_bundle(...)`，然后自行调用预训练接口。

## 命令行

```bash
gutmim-train from-scratch \
  --train-abundance inputs/train_abundance.json --train-taxonomy inputs/taxonomy.json \
  --output artifacts/scratch_training --epochs 3 --batch-size 8 \
  --taxonomy-steps 2000 --device cpu
```

此命令不需要已有模型。输入文件由用户提供，相对路径按当前工作目录解释。用 `gutmim-train from-scratch --help` 查看先验、骨干结构及训练参数。
