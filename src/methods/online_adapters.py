from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1)
    return -(probabilities * torch.log(probabilities.clamp_min(1e-8))).sum(dim=1)


def dirichlet_entropy(logits: torch.Tensor) -> torch.Tensor:
    norms = torch.norm(logits, p=2, dim=-1, keepdim=True).clamp_min(1e-7)
    normalized = logits / norms * norms.detach()
    exp_logits = torch.exp(normalized)
    denom = exp_logits.sum(dim=1, keepdim=True) + 1000.0
    brief = exp_logits / denom
    uncertainty = 1000.0 / denom
    probability = torch.cat([brief, uncertainty], dim=1).clamp_min(1e-7)
    return -(probability * torch.log(probability)).sum(dim=1)


def resolve_last_layer(model: nn.Module) -> tuple[str, nn.Module]:
    if hasattr(model, "classifier") and isinstance(getattr(model, "classifier"), nn.Module):
        return "classifier", getattr(model, "classifier")
    if hasattr(model, "backbone") and hasattr(model.backbone, "fc") and isinstance(model.backbone.fc, nn.Module):
        return "backbone.fc", model.backbone.fc
    linear_modules = [(name, module) for name, module in model.named_modules() if isinstance(module, nn.Linear)]
    if not linear_modules:
        raise KeyError("Could not resolve a last-layer module for adaptation.")
    return linear_modules[-1]


def collect_adaptation_params(model: nn.Module, scope: str = "norm") -> tuple[list[nn.Parameter], list[str]]:
    params: list[nn.Parameter] = []
    names: list[str] = []
    if scope == "last_layer":
        prefix, module = resolve_last_layer(model)
        for param_name, parameter in module.named_parameters(recurse=False):
            params.append(parameter)
            names.append(f"{prefix}.{param_name}")
        return params, names

    if scope != "norm":
        raise KeyError(f"Unknown adaptation scope: {scope}")

    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for param_name, parameter in module.named_parameters(recurse=False):
                if param_name in {"weight", "bias"}:
                    params.append(parameter)
                    names.append(f"{name}.{param_name}")
    return params, names


def configure_model_for_adaptation(model: nn.Module, scope: str = "norm") -> None:
    model.eval()
    model.requires_grad_(False)
    if scope == "last_layer":
        _, module = resolve_last_layer(model)
        module.requires_grad_(True)
        return

    if scope != "norm":
        raise KeyError(f"Unknown adaptation scope: {scope}")

    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.requires_grad_(True)
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
        elif isinstance(module, nn.BatchNorm1d):
            module.train()
            module.requires_grad_(True)
        elif isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
            module.requires_grad_(True)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.0, scope: str = "norm") -> torch.optim.Optimizer:
    params, _ = collect_adaptation_params(model, scope=scope)
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def batched_predict_probabilities(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    previous_mode = model.training
    model.eval()
    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for chunk in torch.split(images, batch_size):
            logits = model(chunk.to(device, non_blocking=True))
            outputs.append(torch.softmax(logits, dim=1).cpu())
    if previous_mode:
        model.train()
    return torch.cat(outputs, dim=0)


def batched_extract_features(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    previous_mode = model.training
    model.eval()
    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for chunk in torch.split(images, batch_size):
            features = model.forward_features(chunk.to(device, non_blocking=True))
            outputs.append(features.detach().cpu())
    if previous_mode:
        model.train()
    return torch.cat(outputs, dim=0)


def weak_augment(images: torch.Tensor, rng: np.random.RandomState) -> torch.Tensor:
    noise = torch.randn_like(images) * 0.02
    shifts_h = int(rng.randint(-2, 3))
    shifts_w = int(rng.randint(-2, 3))
    return torch.roll((images + noise).clamp(-4.0, 4.0), shifts=(shifts_h, shifts_w), dims=(-2, -1))


def probability_agreement(probs_a: torch.Tensor, probs_b: torch.Tensor) -> float:
    return float((probs_a.argmax(dim=1) == probs_b.argmax(dim=1)).float().mean().item())


def entropy_mean(probs: torch.Tensor) -> float:
    return float((-(probs * probs.clamp_min(1e-8).log()).sum(dim=1)).mean().item())


@dataclass
class CandidateAnalysis:
    proxy_value: float
    true_holdout_gain: float
    current_entropy: float
    current_max_prob: float
    consistency_gain: float
    entropy_drop: float
    anchor_drift_penalty: float
    predicted_value_name: str
    selected_fraction: float
    beneficial: int
    harmful: int


class OnlineTTAMethod:
    method_name = "base"

    def __init__(self, model: nn.Module, device: torch.device, config: dict, source_stats: dict | None = None):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.config = config
        self.source_stats = source_stats or {}
        self.base_state = copy.deepcopy(model.state_dict())
        self.safe_state = copy.deepcopy(self.base_state)
        self.batch_counter = 0
        self.negative_streak = 0
        self.analysis_rng = np.random.RandomState(int(config.get("seed", 0)))

    def reset(self) -> None:
        self.model.load_state_dict(copy.deepcopy(self.base_state))
        self.model.eval()
        self.safe_state = copy.deepcopy(self.base_state)
        self.negative_streak = 0
        self.batch_counter = 0

    def predict(self, images: torch.Tensor) -> torch.Tensor:
        return batched_predict_probabilities(
            self.model,
            images,
            device=self.device,
            batch_size=int(self.config.get("microbatch_size", 256)),
        )

    def _clone_model(self) -> nn.Module:
        clone = copy.deepcopy(self.model)
        clone.load_state_dict(copy.deepcopy(self.model.state_dict()))
        return clone.to(self.device)

    def _apply_update(
        self,
        model: nn.Module,
        images: torch.Tensor,
        *,
        loss_mode: str = "softmax",
        lr: float | None = None,
        weight_decay: float | None = None,
        steps: int | None = None,
        fisher_diag: dict[str, torch.Tensor] | None = None,
        fisher_reference: dict[str, torch.Tensor] | None = None,
        fisher_alpha: float = 0.0,
        sample_mask: torch.Tensor | None = None,
        adapt_scope: str | None = None,
        source_l2_alpha: float | None = None,
        reference_state: dict[str, torch.Tensor] | None = None,
        max_grad_norm: float | None = None,
    ) -> tuple[nn.Module, dict]:
        selected = images if sample_mask is None else images[sample_mask]
        if len(selected) == 0:
            return model, {"performed_update": 0, "selected_fraction": 0.0, "loss_value": 0.0}

        scope = str(adapt_scope if adapt_scope is not None else self.config.get("adapt_scope", "norm"))
        configure_model_for_adaptation(model, scope=scope)
        optimizer = build_optimizer(
            model,
            lr=float(lr if lr is not None else self.config.get("lr", 5e-4)),
            weight_decay=float(weight_decay if weight_decay is not None else self.config.get("weight_decay", 0.0)),
            scope=scope,
        )
        loss_fn = dirichlet_entropy if loss_mode == "dirichlet" else softmax_entropy
        source_l2_alpha = float(source_l2_alpha if source_l2_alpha is not None else self.config.get("source_l2_alpha", 0.0))
        reference_state = reference_state or self.base_state
        final_loss = 0.0
        for _ in range(int(steps if steps is not None else self.config.get("steps", 1))):
            optimizer.zero_grad(set_to_none=True)
            logits = model(selected.to(self.device, non_blocking=True))
            loss = loss_fn(logits).mean()
            if fisher_diag and fisher_reference and fisher_alpha > 0.0:
                reg = torch.zeros((), device=self.device)
                for name, parameter in model.named_parameters():
                    if name in fisher_diag and name in fisher_reference:
                        reg = reg + (fisher_diag[name].to(self.device) * (parameter - fisher_reference[name].to(self.device)) ** 2).sum()
                loss = loss + fisher_alpha * reg
            if source_l2_alpha > 0.0:
                reg = torch.zeros((), device=self.device)
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad and name in reference_state:
                        reg = reg + ((parameter - reference_state[name].to(self.device)) ** 2).sum()
                loss = loss + source_l2_alpha * reg
            loss.backward()
            if max_grad_norm is not None or float(self.config.get("max_grad_norm", 0.0)) > 0.0:
                clip_value = float(max_grad_norm if max_grad_norm is not None else self.config.get("max_grad_norm", 0.0))
                if clip_value > 0.0:
                    params, _ = collect_adaptation_params(model, scope=scope)
                    torch.nn.utils.clip_grad_norm_(params, max_norm=clip_value)
            optimizer.step()
            final_loss = float(loss.detach().cpu().item())
        return model, {
            "performed_update": 1,
            "selected_fraction": float(len(selected) / len(images)),
            "loss_value": final_loss,
            "adapt_scope": scope,
        }

    def _default_analysis(self, images: torch.Tensor, labels: torch.Tensor, *, update_mode: str) -> CandidateAnalysis:
        split = int(len(labels) * float(self.config.get("analysis_split", 0.5)))
        split = max(1, min(split, len(labels) - 1))
        permutation = self.analysis_rng.permutation(len(labels))
        adapt_idx = permutation[:split]
        hold_idx = permutation[split:]

        adapt_images = images[adapt_idx]
        hold_images = images[hold_idx]
        hold_labels = labels[hold_idx]

        before_probs = self.predict(hold_images)
        candidate = self._clone_model()
        candidate, update_info = self._apply_update(candidate, adapt_images, loss_mode=update_mode)
        after_probs = batched_predict_probabilities(
            candidate,
            hold_images,
            device=self.device,
            batch_size=int(self.config.get("microbatch_size", 256)),
        )
        before_acc = float((before_probs.argmax(dim=1) == hold_labels.cpu()).float().mean().item())
        after_acc = float((after_probs.argmax(dim=1) == hold_labels.cpu()).float().mean().item())
        current_probs = self.predict(images)
        gain = after_acc - before_acc
        proxy = -entropy_mean(current_probs)
        return CandidateAnalysis(
            proxy_value=float(proxy),
            true_holdout_gain=float(gain),
            current_entropy=entropy_mean(current_probs),
            current_max_prob=float(current_probs.max(dim=1).values.mean().item()),
            consistency_gain=0.0,
            entropy_drop=0.0,
            anchor_drift_penalty=0.0,
            predicted_value_name="neg_entropy",
            selected_fraction=float(update_info["selected_fraction"]),
            beneficial=int(gain > 0.0),
            harmful=int(gain < 0.0),
        )

    def analyze_candidate(self, images: torch.Tensor, labels: torch.Tensor) -> CandidateAnalysis:
        return CandidateAnalysis(
            proxy_value=0.0,
            true_holdout_gain=0.0,
            current_entropy=entropy_mean(self.predict(images)),
            current_max_prob=float(self.predict(images).max(dim=1).values.mean().item()),
            consistency_gain=0.0,
            entropy_drop=0.0,
            anchor_drift_penalty=0.0,
            predicted_value_name="none",
            selected_fraction=0.0,
            beneficial=0,
            harmful=0,
        )

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        return {"action": "skip", "committed": 0, "reset": 0, "selected_fraction": 0.0}


class SourceOnlyMethod(OnlineTTAMethod):
    method_name = "source"


class TentMethod(OnlineTTAMethod):
    method_name = "tent"

    def analyze_candidate(self, images: torch.Tensor, labels: torch.Tensor) -> CandidateAnalysis:
        return self._default_analysis(images, labels, update_mode="softmax")

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        self.model, update_info = self._apply_update(self.model, images, loss_mode="softmax")
        self.safe_state = copy.deepcopy(self.model.state_dict())
        return {"action": "commit", "committed": int(update_info["performed_update"]), "reset": 0, **update_info}


class COMEMethod(OnlineTTAMethod):
    method_name = "come"

    def analyze_candidate(self, images: torch.Tensor, labels: torch.Tensor) -> CandidateAnalysis:
        return self._default_analysis(images, labels, update_mode="dirichlet")

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        self.model, update_info = self._apply_update(self.model, images, loss_mode="dirichlet")
        self.safe_state = copy.deepcopy(self.model.state_dict())
        return {"action": "commit", "committed": int(update_info["performed_update"]), "reset": 0, **update_info}


class EATAMethod(OnlineTTAMethod):
    method_name = "eata"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.current_model_probs: torch.Tensor | None = None

    def reset(self) -> None:
        super().reset()
        self.current_model_probs = None

    def _select_samples(self, model: nn.Module, images: torch.Tensor, current_probs: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = model(images.to(self.device))
        entropies = softmax_entropy(logits)
        margin = float(self.config.get("margin_e0", 0.4)) * math.log(int(self.config.get("num_classes", logits.shape[1])))
        reliable = entropies < margin
        if current_probs is None or reliable.sum().item() == 0:
            next_probs = torch.softmax(logits[reliable], dim=1).mean(dim=0).detach() if reliable.sum().item() > 0 else current_probs
            return reliable.detach().cpu(), next_probs
        probs = torch.softmax(logits[reliable], dim=1)
        cosine = F.cosine_similarity(current_probs.unsqueeze(0), probs, dim=1)
        non_redundant = torch.abs(cosine) < float(self.config.get("d_margin", 0.05))
        selected_indices = torch.zeros(len(images), dtype=torch.bool)
        reliable_indices = torch.where(reliable)[0].detach().cpu()
        selected_indices[reliable_indices[non_redundant.detach().cpu()]] = True
        if selected_indices.sum().item() > 0:
            next_probs = 0.9 * current_probs + 0.1 * torch.softmax(logits[selected_indices.to(self.device)], dim=1).mean(dim=0).detach()
        else:
            next_probs = current_probs
        return selected_indices, next_probs

    def analyze_candidate(self, images: torch.Tensor, labels: torch.Tensor) -> CandidateAnalysis:
        split = int(len(labels) * float(self.config.get("analysis_split", 0.5)))
        split = max(1, min(split, len(labels) - 1))
        permutation = self.analysis_rng.permutation(len(labels))
        adapt_idx = permutation[:split]
        hold_idx = permutation[split:]
        adapt_images = images[adapt_idx]
        hold_images = images[hold_idx]
        hold_labels = labels[hold_idx]
        before_probs = self.predict(hold_images)
        candidate = self._clone_model()
        selected_mask, _ = self._select_samples(candidate, adapt_images, self.current_model_probs)
        candidate, info = self._apply_update(
            candidate,
            adapt_images,
            loss_mode="softmax",
            sample_mask=selected_mask,
            fisher_diag=self.source_stats.get("fisher_diag"),
            fisher_reference=self.source_stats.get("fisher_reference"),
            fisher_alpha=float(self.config.get("fisher_alpha", 0.0)),
        )
        after_probs = batched_predict_probabilities(candidate, hold_images, self.device, int(self.config.get("microbatch_size", 256)))
        current_probs = self.predict(images)
        gain = float((after_probs.argmax(dim=1) == hold_labels.cpu()).float().mean().item() - (before_probs.argmax(dim=1) == hold_labels.cpu()).float().mean().item())
        return CandidateAnalysis(
            proxy_value=float(-entropy_mean(current_probs)),
            true_holdout_gain=gain,
            current_entropy=entropy_mean(current_probs),
            current_max_prob=float(current_probs.max(dim=1).values.mean().item()),
            consistency_gain=0.0,
            entropy_drop=0.0,
            anchor_drift_penalty=0.0,
            predicted_value_name="neg_entropy",
            selected_fraction=float(info["selected_fraction"]),
            beneficial=int(gain > 0.0),
            harmful=int(gain < 0.0),
        )

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        selected_mask, next_probs = self._select_samples(self.model, images, self.current_model_probs)
        self.model, info = self._apply_update(
            self.model,
            images,
            loss_mode="softmax",
            sample_mask=selected_mask,
            fisher_diag=self.source_stats.get("fisher_diag"),
            fisher_reference=self.source_stats.get("fisher_reference"),
            fisher_alpha=float(self.config.get("fisher_alpha", 0.0)),
        )
        self.current_model_probs = next_probs
        if int(info["performed_update"]):
            self.safe_state = copy.deepcopy(self.model.state_dict())
        return {"action": "commit" if int(info["performed_update"]) else "skip", "committed": int(info["performed_update"]), "reset": 0, **info}


class DeYOMethod(OnlineTTAMethod):
    method_name = "deyo"

    def _select_samples(self, model: nn.Module, images: torch.Tensor) -> torch.Tensor:
        logits = model(images.to(self.device))
        probs = torch.softmax(logits, dim=1)
        entropies = softmax_entropy(logits)
        margin = float(self.config.get("margin", 0.5)) * math.log(int(self.config.get("num_classes", logits.shape[1])))
        reliable = entropies < margin

        occluded = images.clone()
        occ_size = int(self.config.get("occlusion_size", max(2, images.shape[-1] // 6)))
        row_start = int(self.config.get("row_start", 0))
        col_start = int(self.config.get("column_start", 0))
        patch = occluded[:, :, row_start : row_start + occ_size, col_start : col_start + occ_size]
        patch_mean = patch.mean(dim=(-2, -1), keepdim=True)
        occluded[:, :, row_start : row_start + occ_size, col_start : col_start + occ_size] = patch_mean
        with torch.no_grad():
            probs_prime = torch.softmax(model(occluded.to(self.device)), dim=1)
        cls = probs.argmax(dim=1)
        plpd = torch.gather(probs, 1, cls[:, None]) - torch.gather(probs_prime, 1, cls[:, None])
        selected = reliable & (plpd.squeeze(1) > float(self.config.get("plpd_threshold", 0.1)))
        return selected.detach().cpu()

    def analyze_candidate(self, images: torch.Tensor, labels: torch.Tensor) -> CandidateAnalysis:
        split = int(len(labels) * float(self.config.get("analysis_split", 0.5)))
        split = max(1, min(split, len(labels) - 1))
        permutation = self.analysis_rng.permutation(len(labels))
        adapt_idx = permutation[:split]
        hold_idx = permutation[split:]
        adapt_images = images[adapt_idx]
        hold_images = images[hold_idx]
        hold_labels = labels[hold_idx]
        before_probs = self.predict(hold_images)
        candidate = self._clone_model()
        selected_mask = self._select_samples(candidate, adapt_images)
        candidate, info = self._apply_update(candidate, adapt_images, loss_mode="softmax", sample_mask=selected_mask)
        after_probs = batched_predict_probabilities(candidate, hold_images, self.device, int(self.config.get("microbatch_size", 256)))
        current_probs = self.predict(images)
        gain = float((after_probs.argmax(dim=1) == hold_labels.cpu()).float().mean().item() - (before_probs.argmax(dim=1) == hold_labels.cpu()).float().mean().item())
        return CandidateAnalysis(
            proxy_value=float(-entropy_mean(current_probs)),
            true_holdout_gain=gain,
            current_entropy=entropy_mean(current_probs),
            current_max_prob=float(current_probs.max(dim=1).values.mean().item()),
            consistency_gain=0.0,
            entropy_drop=0.0,
            anchor_drift_penalty=0.0,
            predicted_value_name="neg_entropy",
            selected_fraction=float(info["selected_fraction"]),
            beneficial=int(gain > 0.0),
            harmful=int(gain < 0.0),
        )

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        selected_mask = self._select_samples(self.model, images)
        self.model, info = self._apply_update(self.model, images, loss_mode="softmax", sample_mask=selected_mask)
        if int(info["performed_update"]):
            self.safe_state = copy.deepcopy(self.model.state_dict())
        return {"action": "commit" if int(info["performed_update"]) else "skip", "committed": int(info["performed_update"]), "reset": 0, **info}


class OursMethod(OnlineTTAMethod):
    method_name = "ours"

    def _feature_prototypes(self) -> torch.Tensor | None:
        prototypes = self.source_stats.get("prototypes")
        if prototypes is None:
            return None
        return prototypes.to(self.device)

    def _proxy_components_once(self, images: torch.Tensor) -> dict[str, float]:
        split = int(len(images) * float(self.config.get("analysis_split", 0.5)))
        split = max(1, min(split, len(images) - 1))
        permutation = self.analysis_rng.permutation(len(images))
        adapt_idx = permutation[:split]
        hold_idx = permutation[split:]
        adapt_images = images[adapt_idx]
        hold_images = images[hold_idx]

        before_probs = self.predict(hold_images)
        candidate = self._clone_model()
        candidate, info = self._apply_update(candidate, adapt_images, loss_mode="softmax")
        after_probs = batched_predict_probabilities(candidate, hold_images, self.device, int(self.config.get("microbatch_size", 256)))

        aug_hold = weak_augment(hold_images, self.analysis_rng)
        aug_before = self.predict(aug_hold)
        aug_after = batched_predict_probabilities(candidate, aug_hold, self.device, int(self.config.get("microbatch_size", 256)))
        consistency_gain = probability_agreement(after_probs, aug_after) - probability_agreement(before_probs, aug_before)
        entropy_drop = entropy_mean(before_probs) - entropy_mean(after_probs)

        anchor_penalty = 0.0
        alignment_gain = 0.0
        prototypes = self._feature_prototypes()
        if prototypes is not None and hasattr(candidate, "forward_features"):
            base_features = batched_extract_features(self.model, hold_images, self.device, int(self.config.get("microbatch_size", 256))).to(self.device)
            cand_features = batched_extract_features(candidate, hold_images, self.device, int(self.config.get("microbatch_size", 256))).to(self.device)
            base_norm = F.normalize(base_features, dim=1)
            cand_norm = F.normalize(cand_features, dim=1)
            proto_norm = F.normalize(prototypes, dim=1)
            similarities = base_norm @ proto_norm.T
            near_source = similarities.max(dim=1).values > float(self.config.get("anchor_similarity_threshold", 0.6))
            confident = before_probs.max(dim=1).values.to(self.device) > float(self.config.get("anchor_confidence_threshold", 0.7))
            mask = near_source & confident
            if mask.any():
                before_alignment = similarities.max(dim=1).values[mask]
                after_alignment = (cand_norm @ proto_norm.T).max(dim=1).values[mask]
                alignment_gain = float((after_alignment - before_alignment).mean().item())
                drift = 1.0 - F.cosine_similarity(base_norm[mask], cand_norm[mask], dim=1)
                anchor_penalty = float(drift.mean().item())

        proxy = (
            float(self.config.get("consistency_weight", 1.0)) * consistency_gain
            + float(self.config.get("entropy_weight", 1.0)) * entropy_drop
            + float(self.config.get("anchor_weight", 1.0)) * (alignment_gain - anchor_penalty)
        )
        return {
            "proxy_value": float(proxy),
            "consistency_gain": float(consistency_gain),
            "entropy_drop": float(entropy_drop),
            "anchor_drift_penalty": float(anchor_penalty),
            "anchor_alignment_gain": float(alignment_gain),
            "selected_fraction": float(info["selected_fraction"]),
        }

    def _shadow_proxy_once(self, images: torch.Tensor, labels: torch.Tensor) -> CandidateAnalysis:
        split = int(len(labels) * float(self.config.get("analysis_split", 0.5)))
        split = max(1, min(split, len(labels) - 1))
        permutation = self.analysis_rng.permutation(len(labels))
        adapt_idx = permutation[:split]
        hold_idx = permutation[split:]
        adapt_images = images[adapt_idx]
        hold_images = images[hold_idx]
        hold_labels = labels[hold_idx]

        before_probs = self.predict(hold_images)
        candidate = self._clone_model()
        candidate, info = self._apply_update(candidate, adapt_images, loss_mode="softmax")
        after_probs = batched_predict_probabilities(candidate, hold_images, self.device, int(self.config.get("microbatch_size", 256)))

        aug_hold = weak_augment(hold_images, self.analysis_rng)
        aug_before = self.predict(aug_hold)
        aug_after = batched_predict_probabilities(candidate, aug_hold, self.device, int(self.config.get("microbatch_size", 256)))
        consistency_gain = probability_agreement(after_probs, aug_after) - probability_agreement(before_probs, aug_before)
        entropy_drop = entropy_mean(before_probs) - entropy_mean(after_probs)

        anchor_penalty = 0.0
        alignment_gain = 0.0
        prototypes = self._feature_prototypes()
        if prototypes is not None and hasattr(candidate, "forward_features"):
            base_features = batched_extract_features(self.model, hold_images, self.device, int(self.config.get("microbatch_size", 256))).to(self.device)
            cand_features = batched_extract_features(candidate, hold_images, self.device, int(self.config.get("microbatch_size", 256))).to(self.device)
            base_norm = F.normalize(base_features, dim=1)
            cand_norm = F.normalize(cand_features, dim=1)
            proto_norm = F.normalize(prototypes, dim=1)
            similarities = base_norm @ proto_norm.T
            near_source = similarities.max(dim=1).values > float(self.config.get("anchor_similarity_threshold", 0.6))
            confident = before_probs.max(dim=1).values.to(self.device) > float(self.config.get("anchor_confidence_threshold", 0.7))
            mask = near_source & confident
            if mask.any():
                before_alignment = similarities.max(dim=1).values[mask]
                after_alignment = (cand_norm @ proto_norm.T).max(dim=1).values[mask]
                alignment_gain = float((after_alignment - before_alignment).mean().item())
                drift = 1.0 - F.cosine_similarity(base_norm[mask], cand_norm[mask], dim=1)
                anchor_penalty = float(drift.mean().item())

        proxy = (
            float(self.config.get("consistency_weight", 1.0)) * consistency_gain
            + float(self.config.get("entropy_weight", 1.0)) * entropy_drop
            + float(self.config.get("anchor_weight", 1.0)) * (alignment_gain - anchor_penalty)
        )
        gain = float((after_probs.argmax(dim=1) == hold_labels.cpu()).float().mean().item() - (before_probs.argmax(dim=1) == hold_labels.cpu()).float().mean().item())
        current_probs = self.predict(images)
        return CandidateAnalysis(
            proxy_value=float(proxy),
            true_holdout_gain=gain,
            current_entropy=entropy_mean(current_probs),
            current_max_prob=float(current_probs.max(dim=1).values.mean().item()),
            consistency_gain=float(consistency_gain),
            entropy_drop=float(entropy_drop),
            anchor_drift_penalty=float(anchor_penalty),
            predicted_value_name="update_value_proxy",
            selected_fraction=float(info["selected_fraction"]),
            beneficial=int(gain > 0.0),
            harmful=int(gain < 0.0),
        )

    def analyze_candidate(self, images: torch.Tensor, labels: torch.Tensor) -> CandidateAnalysis:
        analyses = [self._shadow_proxy_once(images, labels) for _ in range(int(self.config.get("split_count", 2)))]
        mean_proxy = float(np.mean([row.proxy_value for row in analyses]))
        mean_gain = float(np.mean([row.true_holdout_gain for row in analyses]))
        return CandidateAnalysis(
            proxy_value=mean_proxy,
            true_holdout_gain=mean_gain,
            current_entropy=float(np.mean([row.current_entropy for row in analyses])),
            current_max_prob=float(np.mean([row.current_max_prob for row in analyses])),
            consistency_gain=float(np.mean([row.consistency_gain for row in analyses])),
            entropy_drop=float(np.mean([row.entropy_drop for row in analyses])),
            anchor_drift_penalty=float(np.mean([row.anchor_drift_penalty for row in analyses])),
            predicted_value_name="update_value_proxy",
            selected_fraction=float(np.mean([row.selected_fraction for row in analyses])),
            beneficial=int(mean_gain > 0.0),
            harmful=int(mean_gain < 0.0),
        )

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        proxy_rows = [self._proxy_components_once(images) for _ in range(int(self.config.get("split_count", 2)))]
        proxy = float(np.mean([row["proxy_value"] for row in proxy_rows]))
        selected_fraction = float(np.mean([row["selected_fraction"] for row in proxy_rows]))
        current_probs = self.predict(images)
        current_entropy = entropy_mean(current_probs)
        current_max_prob = float(current_probs.max(dim=1).values.mean().item())
        tau_pos = float(self.config.get("tau_pos", 0.0))
        tau_neg = float(self.config.get("tau_neg", -0.01))
        min_current_entropy = float(self.config.get("min_current_entropy", -1.0))
        max_current_confidence = float(self.config.get("max_current_confidence", 1.1))
        guard_active = current_entropy < min_current_entropy or current_max_prob > max_current_confidence

        if proxy > tau_pos and not guard_active:
            self.model, info = self._apply_update(self.model, images, loss_mode="softmax")
            self.safe_state = copy.deepcopy(self.model.state_dict())
            self.negative_streak = 0
            info["selected_fraction"] = selected_fraction
            return {
                "action": "commit",
                "committed": int(info["performed_update"]),
                "reset": 0,
                "proxy_value": proxy,
                "guard_active": int(guard_active),
                "current_entropy": current_entropy,
                "current_max_prob": current_max_prob,
                **info,
            }

        self.negative_streak += int(proxy < tau_neg)
        if self.negative_streak >= int(self.config.get("reset_patience", 3)):
            self.model.load_state_dict(copy.deepcopy(self.safe_state))
            self.negative_streak = 0
            return {
                "action": "reset",
                "committed": 0,
                "reset": 1,
                "selected_fraction": selected_fraction,
                "performed_update": 0,
                "proxy_value": proxy,
                "guard_active": int(guard_active),
                "current_entropy": current_entropy,
                "current_max_prob": current_max_prob,
            }
        return {
            "action": "skip",
            "committed": 0,
            "reset": 0,
            "selected_fraction": selected_fraction,
            "performed_update": 0,
            "proxy_value": proxy,
            "guard_active": int(guard_active),
            "current_entropy": current_entropy,
            "current_max_prob": current_max_prob,
        }


class EntropyGateMethod(TentMethod):
    method_name = "entropy_gate"

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        current_probs = self.predict(images)
        current_entropy = entropy_mean(current_probs)
        if current_entropy < float(self.config.get("entropy_threshold", 0.6)):
            return {
                "action": "skip",
                "committed": 0,
                "reset": 0,
                "selected_fraction": 0.0,
                "performed_update": 0,
                "proxy_value": current_entropy,
                "current_entropy": current_entropy,
                "current_max_prob": float(current_probs.max(dim=1).values.mean().item()),
            }
        self.model, info = self._apply_update(self.model, images, loss_mode="softmax")
        self.safe_state = copy.deepcopy(self.model.state_dict())
        return {
            "action": "commit",
            "committed": int(info["performed_update"]),
            "reset": 0,
            "proxy_value": current_entropy,
            "current_entropy": current_entropy,
            "current_max_prob": float(current_probs.max(dim=1).values.mean().item()),
            **info,
        }


class MaxProbGateMethod(TentMethod):
    method_name = "maxprob_gate"

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        current_probs = self.predict(images)
        current_max_prob = float(current_probs.max(dim=1).values.mean().item())
        if current_max_prob > float(self.config.get("maxprob_threshold", 0.8)):
            return {
                "action": "skip",
                "committed": 0,
                "reset": 0,
                "selected_fraction": 0.0,
                "performed_update": 0,
                "proxy_value": 1.0 - current_max_prob,
                "current_entropy": entropy_mean(current_probs),
                "current_max_prob": current_max_prob,
            }
        self.model, info = self._apply_update(self.model, images, loss_mode="softmax")
        self.safe_state = copy.deepcopy(self.model.state_dict())
        return {
            "action": "commit",
            "committed": int(info["performed_update"]),
            "reset": 0,
            "proxy_value": 1.0 - current_max_prob,
            "current_entropy": entropy_mean(current_probs),
            "current_max_prob": current_max_prob,
            **info,
        }


class RandomGateMethod(TentMethod):
    method_name = "random_gate"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.random_state = np.random.RandomState(int(self.config.get("seed", 0)))

    def adapt_on_batch(self, images: torch.Tensor) -> dict[str, Any]:
        self.batch_counter += 1
        current_probs = self.predict(images)
        if self.random_state.rand() >= float(self.config.get("budget_ratio", 0.1)):
            return {
                "action": "skip",
                "committed": 0,
                "reset": 0,
                "selected_fraction": 0.0,
                "performed_update": 0,
                "proxy_value": 0.0,
                "current_entropy": entropy_mean(current_probs),
                "current_max_prob": float(current_probs.max(dim=1).values.mean().item()),
            }
        self.model, info = self._apply_update(self.model, images, loss_mode="softmax")
        self.safe_state = copy.deepcopy(self.model.state_dict())
        return {
            "action": "commit",
            "committed": int(info["performed_update"]),
            "reset": 0,
            "proxy_value": 0.0,
            "current_entropy": entropy_mean(current_probs),
            "current_max_prob": float(current_probs.max(dim=1).values.mean().item()),
            **info,
        }


def build_method(name: str, model: nn.Module, device: torch.device, config: dict, source_stats: dict | None = None) -> OnlineTTAMethod:
    registry = {
        "source": SourceOnlyMethod,
        "tent": TentMethod,
        "eata": EATAMethod,
        "deyo": DeYOMethod,
        "come": COMEMethod,
        "ours": OursMethod,
        "entropy_gate": EntropyGateMethod,
        "maxprob_gate": MaxProbGateMethod,
        "random_gate": RandomGateMethod,
    }
    if name not in registry:
        raise KeyError(f"Unknown online TTA method: {name}")
    return registry[name](model=model, device=device, config=config, source_stats=source_stats)
