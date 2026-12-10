"""Small task heads on the GutMIM sample representation."""
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import torch
from torch import nn
from gutmim.artifacts import read_json, relative_file, sha256, write_json
from gutmim.modeling import GutMIMModel

@dataclass
class TaskConfig:
    task: str
    num_outputs: int
    pooling: str = "mean"
    head_hidden_dim: int | None = None
    head_dropout: float = 0.1
    freeze_backbone: bool = False

    def __post_init__(self):
        if self.task not in {"classification", "multilabel", "regression"}:
            raise ValueError("unsupported task")
        minimum = 2 if self.task == "classification" else 1
        if isinstance(self.num_outputs, bool) or not isinstance(self.num_outputs, int) or self.num_outputs < minimum:
            raise ValueError("invalid number of task outputs")
        if self.pooling not in {"mean", "max"}:
            raise ValueError("pooling must be mean or max")
        if self.head_hidden_dim is not None and (isinstance(self.head_hidden_dim, bool) or not isinstance(self.head_hidden_dim, int) or self.head_hidden_dim < 1):
            raise ValueError("head_hidden_dim must be a positive integer")
        if not math.isfinite(self.head_dropout) or not 0 <= self.head_dropout < 1 or not isinstance(self.freeze_backbone, bool):
            raise ValueError("invalid head dropout or backbone freeze option")

class _TaskModel(nn.Module):
    def __init__(self, base_model, task_config, seed=42):
        super().__init__()
        self.base_model, self.task_config = base_model, task_config
        width = base_model.config.d_model
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if task_config.head_hidden_dim is None:
                self.head = nn.Sequential(nn.Dropout(task_config.head_dropout), nn.Linear(width, task_config.num_outputs))
            else:
                self.head = nn.Sequential(nn.Linear(width, task_config.head_hidden_dim), nn.GELU(),
                                          nn.Dropout(task_config.head_dropout), nn.Linear(task_config.head_hidden_dim, task_config.num_outputs))
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(not task_config.freeze_backbone)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.task_config.freeze_backbone:
            self.base_model.eval()
        return self

    def forward(self, model_inputs):
        output = self.base_model(model_inputs)
        hidden, real = output["hidden_states"], output["input_mask"].bool()
        if not bool(real.any(-1).all()):
            raise ValueError("every sample must contain a real token")
        if self.task_config.pooling == "mean":
            weights = real.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(1) / weights.sum(1)
        else:
            pooled = hidden.masked_fill(~real.unsqueeze(-1), float("-inf")).amax(1)
        return {"logits": self.head(pooled)}

    def save_pretrained(self, directory):
        target = Path(directory).expanduser().resolve()
        if target.exists():
            raise FileExistsError("task-model destination must not already exist")
        target.mkdir(parents=True)
        self.base_model.save_pretrained(target / "backbone")
        write_json(target / "task_config.json", asdict(self.task_config))
        torch.save({key: value.detach().cpu().clone() for key, value in self.head.state_dict().items()}, target / "head.pt")
        write_json(target / "manifest.json", {"schema": "gutmim.task_bundle", "files": {
            name: sha256(target / name) for name in ("task_config.json", "head.pt", "backbone/manifest.json")}})

    @classmethod
    def from_finetuned(cls, directory, *, device="cpu"):
        root = Path(directory).expanduser().resolve()
        manifest = read_json(relative_file(root, "manifest.json"))
        required = {"task_config.json", "head.pt", "backbone/manifest.json"}
        if manifest.get("schema") != "gutmim.task_bundle" or set(manifest.get("files", {})) != required:
            raise ValueError("invalid task-model bundle")
        for name, expected in manifest["files"].items():
            if sha256(relative_file(root, name)) != expected:
                raise ValueError("task-model content hash mismatch")
        config = TaskConfig(**read_json(root / "task_config.json"))
        base = GutMIMModel.from_pretrained(root / "backbone", device=device)
        common = dict(pooling=config.pooling, head_hidden_dim=config.head_hidden_dim,
                      head_dropout=config.head_dropout, freeze_backbone=config.freeze_backbone)
        if issubclass(cls, GutMIMForClassification):
            if config.task not in {"classification", "multilabel"}:
                raise ValueError("saved model is not a classifier")
            result = cls(base, num_classes=config.num_outputs, multilabel=config.task == "multilabel", **common)
        else:
            if config.task != "regression":
                raise ValueError("saved model is not a regressor")
            result = cls(base, num_targets=config.num_outputs, **common)
        result.head.load_state_dict(torch.load(root / "head.pt", map_location="cpu", weights_only=True), strict=True)
        result.to(device)
        result.eval()
        return result

class GutMIMForClassification(_TaskModel):
    def __init__(self, base_model, *, num_classes, multilabel=False, pooling="mean", head_hidden_dim=None,
                 head_dropout=0.1, freeze_backbone=False, seed=42):
        if not isinstance(multilabel, bool):
            raise ValueError("multilabel must be boolean")
        super().__init__(base_model, TaskConfig("multilabel" if multilabel else "classification", num_classes,
                         pooling, head_hidden_dim, head_dropout, freeze_backbone), seed)

    @classmethod
    def from_pretrained(cls, directory, *, num_classes, device="cpu", **kwargs):
        return cls(GutMIMModel.from_pretrained(directory, device=device), num_classes=num_classes, **kwargs).to(device)

class GutMIMForRegression(_TaskModel):
    def __init__(self, base_model, *, num_targets=1, pooling="mean", head_hidden_dim=None,
                 head_dropout=0.1, freeze_backbone=False, seed=42):
        super().__init__(base_model, TaskConfig("regression", num_targets, pooling, head_hidden_dim,
                         head_dropout, freeze_backbone), seed)

    @classmethod
    def from_pretrained(cls, directory, *, num_targets=1, device="cpu", **kwargs):
        return cls(GutMIMModel.from_pretrained(directory, device=device), num_targets=num_targets, **kwargs).to(device)
