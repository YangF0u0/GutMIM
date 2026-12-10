"""User-data masked taxonomy and abundance training on fixed prior assets."""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from gutmim.modeling import GutMIMModel
from gutmim.training import TrainingConfig, _Trainer

@dataclass
class PretrainingConfig(TrainingConfig):
    taxonomy_mask_ratio: float = 0.15
    abundance_mask_ratio: float = 0.15
    taxonomy_loss_weight: float = 1.0
    abundance_loss_weight: float = 1.0
    huber_delta: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        for name in ("taxonomy_mask_ratio", "abundance_mask_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(name + " must be between zero and one")
        for name in ("taxonomy_loss_weight", "abundance_loss_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(name + " must be finite and nonnegative")
        if self.taxonomy_loss_weight + self.abundance_loss_weight == 0:
            raise ValueError("enable at least one pretraining objective")
        if not math.isfinite(self.huber_delta) or self.huber_delta <= 0:
            raise ValueError("huber_delta must be finite and positive")

def random_mask(valid, ratio, generator, *, keep_visible=False):
    mask = torch.zeros_like(valid, dtype=torch.bool)
    for row in range(valid.shape[0]):
        positions = torch.nonzero(valid[row], as_tuple=False).flatten()
        maximum = len(positions) - int(keep_visible)
        if maximum < 1:
            continue
        count = min(maximum, max(1, round(len(positions) * ratio)))
        order = torch.randperm(len(positions), generator=generator)[:count]
        mask[row, positions[order]] = True
    return mask

def taxonomy_view(model_inputs, mask):
    inputs = dict(model_inputs)
    for name in ("data_taxon_ids", "data_residual_ids", "reference_anchor_id", "reference_match_depth", "cooccurrence_id", "co_available"):
        inputs[name] = inputs[name].masked_fill(mask, 0)
    inputs["taxonomy_task_mask"] = mask
    inputs["cooccurrence_task_mask"] = mask
    return inputs

def abundance_view(model_inputs, mask):
    real = model_inputs["input_mask"].bool()
    visible = real & ~mask
    reference = (model_inputs["abund_vals"] * visible).sum(-1) / visible.sum(-1).clamp_min(1)
    centered = model_inputs["abund_vals"] - reference.unsqueeze(-1)
    inputs = dict(model_inputs)
    inputs["abund_vals"] = centered.masked_fill(~visible, 0)
    inputs["abundance_task_mask"] = mask
    return inputs, centered

def sample_term(values, positions, batch_size):
    sums = values.new_zeros(batch_size).index_add(0, positions[:, 0], values)
    counts = values.new_zeros(batch_size).index_add(0, positions[:, 0], torch.ones_like(values))
    valid = counts.gt(0)
    return (sums[valid] / counts[valid]).sum(), int(valid.sum())

class GutMIMPretrainer(_Trainer):
    def __init__(self, model, config=None):
        if not isinstance(model, GutMIMModel):
            raise TypeError("pretraining requires a GutMIMModel")
        config = config or PretrainingConfig()
        if not isinstance(config, PretrainingConfig):
            raise TypeError("config must be a PretrainingConfig")
        super().__init__(model, config)
        self.loss_weights = {"taxonomy_loss": config.taxonomy_loss_weight, "abundance_loss": config.abundance_loss_weight}

    def _loss(self, batch, generator):
        real = batch.features.model_inputs["input_mask"].bool()
        known = real & batch.taxonomy_nodes.gt(0)
        taxonomy_mask = random_mask(known, self.config.taxonomy_mask_ratio, generator)
        abundance_mask = random_mask(real, self.config.abundance_mask_ratio, generator, keep_visible=True)
        batch = batch.to(self.device)
        inputs = batch.features.model_inputs
        terms, losses = {}, []
        if self.config.taxonomy_loss_weight and bool(taxonomy_mask.any()):
            mask = taxonomy_mask.to(self.device)
            output = self.model(taxonomy_view(inputs, mask))
            positions = output["taxonomy_positions"]
            nodes = batch.taxonomy_nodes[positions[:, 0], positions[:, 1]]
            paths = self.model.mtm.target_paths(nodes)
            nll = self.model.mtm.edge_negative_log_probs(output["taxonomy_logits"], paths).sum(-1)
            total, count = sample_term(nll, positions, real.shape[0])
            terms["taxonomy_loss"] = (total, count)
            losses.append(self.config.taxonomy_loss_weight * total / count)
        if self.config.abundance_loss_weight and bool(abundance_mask.any()):
            mask = abundance_mask.to(self.device)
            view, targets = abundance_view(inputs, mask)
            prediction = self.model(view)["abundance_prediction"]
            values = F.huber_loss(prediction[mask], targets[mask], reduction="none", delta=self.config.huber_delta)
            total, count = sample_term(values, torch.nonzero(mask, as_tuple=False), real.shape[0])
            terms["abundance_loss"] = (total, count)
            losses.append(self.config.abundance_loss_weight * total / count)
        counts = {"real_tokens": int(real.sum()), "taxonomy_supported_tokens": int(known.sum()),
                  "taxonomy_unsupported_tokens": int((real & ~known).sum()),
                  "abundance_singleton_samples": int(real.sum(-1).eq(1).sum())}
        return (sum(losses) if losses else None), terms, counts
