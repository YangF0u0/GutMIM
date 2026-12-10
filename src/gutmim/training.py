"""Shared optimizer loop and generic supervised training."""
from dataclasses import asdict, dataclass
import copy
import math
from pathlib import Path
import random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from gutmim.artifacts import write_json

@dataclass
class TrainingConfig:
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    gradient_clip: float | None = 1.0
    seed: int = 42
    device: str = "cpu"
    num_workers: int = 0
    max_steps: int | None = None
    patience: int | None = None

    def __post_init__(self):
        for name in ("epochs", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(name + " must be a positive integer")
        for name in ("seed", "num_workers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(name + " must be a nonnegative integer")
        for name in ("learning_rate", "weight_decay"):
            value = getattr(self, name)
            if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value) or value < 0 or (name == "learning_rate" and value == 0):
                raise ValueError(name + " is invalid")
        for name in ("gradient_clip",):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(name + " must be finite and positive")
        for name in ("max_steps", "patience"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(name + " must be a positive integer")
        torch.device(self.device)

class _Trainer:
    def __init__(self, model, config):
        if not isinstance(config, TrainingConfig):
            raise TypeError("config must be a TrainingConfig")
        self.model, self.config = model, config
        self.device = torch.device(config.device)
        self.model.to(self.device)

    def _check_dataset(self, dataset):
        from gutmim.datasets import GutMIMDataset
        if not isinstance(dataset, GutMIMDataset):
            raise TypeError("data must be a GutMIMDataset")
        backbone = getattr(self.model, "base_model", self.model)
        expected = backbone.asset_fingerprints
        processor = dataset.processor
        actual = getattr(processor, "asset_fingerprints", {})
        if any(actual.get(key) != expected.get(key) for key in ("taxonomy_pool", "taxonomy_encoder", "data_task_vocabulary", "cooccurrence_asset")):
            raise ValueError("dataset processor and model must use the same frozen assets")
        if processor.processing["max_length"] > backbone.config.max_len:
            raise ValueError("processor max_length exceeds the model sequence limit")

    def _loader(self, dataset, shuffle=False, generator=None):
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle,
                          num_workers=self.config.num_workers, collate_fn=dataset.collate, generator=generator)

    def _epoch(self, dataset, training, mask_generator, loader_generator=None, remaining_steps=None):
        self.model.train(training)
        totals, counts, steps = {}, {}, 0
        with torch.set_grad_enabled(training):
            for batch in self._loader(dataset, shuffle=training, generator=loader_generator):
                if training and remaining_steps is not None and steps >= remaining_steps:
                    break
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                loss, terms, audit = self._loss(batch, mask_generator)
                for key, (value, count) in terms.items():
                    previous = totals.get(key, (0.0, 0))
                    totals[key] = (previous[0] + float(value.detach()), previous[1] + int(count))
                for key, value in audit.items():
                    counts[key] = counts.get(key, 0) + int(value)
                if loss is None:
                    continue
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("training objective is not finite")
                if training:
                    loss.backward()
                    if self.config.gradient_clip is not None:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip, error_if_nonfinite=True)
                    self.optimizer.step()
                    steps += 1
        metrics = {key: total / count for key, (total, count) in totals.items() if count}
        active = {key: weight for key, weight in self.loss_weights.items() if weight and key in metrics}
        if not active:
            raise ValueError("data has no eligible supervised targets for the enabled objectives")
        metrics["loss"] = sum(weight * metrics[key] for key, weight in active.items())
        metrics.update(counts)
        return metrics, steps

    def fit(self, train_data, *, validation_data=None, output_dir=None):
        self._check_dataset(train_data)
        if self.config.patience is not None and validation_data is None:
            raise ValueError("early stopping requires explicit validation_data")
        if validation_data is not None:
            self._check_dataset(validation_data)
            if set(train_data.sample_ids).intersection(validation_data.sample_ids):
                raise ValueError("training and validation sample IDs must be disjoint")
        output = None if output_dir is None else Path(output_dir).expanduser().resolve()
        if output is not None and output.exists():
            raise FileExistsError("training output directory must not already exist")
        base_model = getattr(self.model, "base_model", self.model)
        source = getattr(base_model, "_bundle_root", None)
        if output is not None and source is not None and (output == source or source in output.parents or output in source.parents):
            raise ValueError("training output must be separate from the source model bundle")
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)
        loader_generator = torch.Generator().manual_seed(self.config.seed)
        mask_generator = torch.Generator().manual_seed(self.config.seed)
        parameters = [value for value in self.model.parameters() if value.requires_grad]
        if not parameters:
            raise ValueError("model has no trainable parameters")
        self.optimizer = torch.optim.AdamW(parameters, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        history, best_state, best_loss, stale, total_steps = [], None, float("inf"), 0, 0
        for epoch in range(self.config.epochs):
            remaining = None if self.config.max_steps is None else self.config.max_steps - total_steps
            metrics, steps = self._epoch(train_data, True, mask_generator, loader_generator, remaining)
            total_steps += steps
            record = {"epoch": epoch + 1, "steps": total_steps, "train": metrics}
            if validation_data is not None:
                validation, _ = self._epoch(validation_data, False, torch.Generator().manual_seed(self.config.seed + 1))
                record["validation"] = validation
                if validation["loss"] < best_loss:
                    best_loss, stale = validation["loss"], 0
                    best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
                else:
                    stale += 1
            history.append(record)
            if self.config.max_steps is not None and total_steps >= self.config.max_steps:
                break
            if self.config.patience is not None and stale >= self.config.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state, strict=True)
        self.model.eval()
        result = {"history": history, "optimizer_steps": total_steps,
                  "selection": "best_validation_loss" if validation_data is not None else "last_training_state"}
        if hasattr(self, "objective_config"):
            result["objective_config"] = self.objective_config
        if output is not None:
            output.mkdir(parents=True)
            self.model.save_pretrained(output / "model")
            write_json(output / "training_config.json", asdict(self.config))
            write_json(output / "history.json", result)
        return result

    def evaluate(self, dataset):
        self._check_dataset(dataset)
        metrics, _ = self._epoch(dataset, False, torch.Generator().manual_seed(self.config.seed + 1))
        return metrics

class GutMIMTrainer(_Trainer):
    def __init__(self, model, config=None, *, class_weights=None, positive_weights=None, regression_loss="mse", huber_delta=1.0):
        from gutmim.tasks import _TaskModel
        if not isinstance(model, _TaskModel):
            raise TypeError("supervised training requires a classification or regression model")
        super().__init__(model, config or TrainingConfig())
        self.loss_weights = {"supervised_loss": 1.0}
        if regression_loss not in {"mse", "huber"} or not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError("invalid regression loss or Huber delta")
        self.regression_loss, self.huber_delta = regression_loss, huber_delta
        self.class_weights = self._weights(class_weights)
        self.positive_weights = self._weights(positive_weights)
        self.objective_config = {"regression_loss": regression_loss, "huber_delta": huber_delta,
                                 "class_weights": None if self.class_weights is None else self.class_weights.cpu().tolist(),
                                 "positive_weights": None if self.positive_weights is None else self.positive_weights.cpu().tolist()}
        task = model.task_config.task
        if self.class_weights is not None and task != "classification":
            raise ValueError("class_weights are supported for single-label classification only")
        if self.positive_weights is not None and task != "multilabel":
            raise ValueError("positive_weights are supported for multilabel classification only")

    def _weights(self, values):
        if values is None:
            return None
        result = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        if result.shape != (self.model.task_config.num_outputs,) or not bool(torch.isfinite(result).all()) or bool((result <= 0).any()):
            raise ValueError("weights must be finite positive values, one for each output")
        return result

    def _loss(self, batch, generator):
        if batch.labels is None:
            raise ValueError("supervised training and evaluation require sample-aligned labels")
        batch = batch.to(self.device)
        logits = self.model(batch.features.model_inputs)["logits"]
        task = self.model.task_config.task
        raw = torch.as_tensor(batch.labels, device=self.device)
        if task == "classification":
            if raw.ndim != 1 or raw.dtype == torch.bool or raw.is_floating_point() or bool((raw < 0).any()) or bool((raw >= logits.shape[1]).any()):
                raise ValueError("classification labels must be integer class indices in range")
            labels = raw.long()
            values = F.cross_entropy(logits, labels, weight=self.class_weights, reduction="none")
            extra = {"accuracy": ((logits.argmax(-1) == labels).float().sum(), len(labels))}
        else:
            labels = raw.float()
            if labels.ndim == 1 and logits.shape[1] == 1:
                labels = labels.unsqueeze(-1)
            if labels.shape != logits.shape or not bool(torch.isfinite(labels).all()):
                raise ValueError("labels must be finite and match the configured output dimensions")
            if task == "multilabel":
                if bool(((labels != 0) & (labels != 1)).any()):
                    raise ValueError("multilabel targets must contain only zero and one")
                values = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.positive_weights, reduction="none").mean(-1)
                extra = {"label_accuracy": (((logits.sigmoid() >= 0.5) == labels.bool()).float().sum(), labels.numel())}
            else:
                values = (F.mse_loss(logits, labels, reduction="none") if self.regression_loss == "mse" else F.huber_loss(logits, labels, reduction="none", delta=self.huber_delta)).mean(-1)
                extra = {"mae": ((logits - labels).abs().sum(), labels.numel()), "mse": ((logits - labels).square().sum(), labels.numel())}
        terms = {"supervised_loss": (values.sum(), len(values)), **extra}
        return values.mean(), terms, {}

    @torch.inference_mode()
    def predict(self, dataset, *, threshold=0.5):
        self._check_dataset(dataset)
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("threshold must be between zero and one")
        self.model.eval()
        scores, ids = [], []
        for batch in self._loader(dataset):
            batch = batch.to(self.device)
            scores.append(self.model(batch.features.model_inputs)["logits"].cpu())
            ids.extend(batch.features.sample_ids)
        logits = torch.cat(scores)
        result = {"sample_ids": tuple(ids), "logits": logits}
        task = self.model.task_config.task
        if task == "classification":
            result.update(probabilities=logits.softmax(-1), predictions=logits.argmax(-1))
        elif task == "multilabel":
            result.update(probabilities=logits.sigmoid(), predictions=logits.sigmoid().ge(threshold))
        else:
            result["predictions"] = logits
        return result
