# GutMIM

GutMIM 用于肠道微生物群的表征提取与遮罩重建。本仓库提供 Python 软件、真实预训练权重、冻结先验和初步推理验证结果。

## 安装与权重

先安装 Python、Git 和 Git LFS，克隆本仓库并进入仓库目录，然后执行：

```bash
git lfs install
git lfs pull
python -m pip install .
```

完整模型位于 [`pretrained/gutmim/`](pretrained/gutmim/)，其中的大文件由 Git LFS 管理。
模型加载需要该目录中的全部文件，仅下载 `model.pt` 不足以运行。
软件不会自动选择模型、下载训练数据或重新拟合先验。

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

## 已完成的初步验证

已在计算节点完成软件安装、合成输入契约测试、真实权重严格加载、表征提取、PAD 隔离、遮罩重建、
模型搬移后的保存加载，以及导出模型与原始预训练模型的输出一致性检查。
具体形状、内容哈希和数值误差见 [`validation/inference.json`](validation/inference.json)。

验证使用合成丰度与冻结训练词表中的 taxonomy 身份，确认软件推理链路和模型导出正确性；
它不代表独立测试集上的疾病预测或生物学性能评估。
模型包不包含优化器状态、训练样本、服务器路径或私人配置。

自行导出模型或复验时，请参考 [模型包说明](docs/model_bundle.md) 和 `slurm/` 中的脚本。
