"""
MoSTE: Mixture of Spatio-Temporal Experts adapters for video deepfake detection.

A frozen CLIP ViT-L/14 image encoder processes the B*T frames of a clip. After every
transformer block an adapter (``DecoupledSTMoEAdapter``) is added:

    x -> down-proj (C -> d) -> GELU
      -> x + SpatialMoE(LN_s(x)) + TemporalMoE(LN_t(x)) -> GELU
      -> up-proj (d -> C) -> GELU -> + x (residual)

* Spatial experts: multi-head self-attention across the tokens of one frame.
* Temporal experts: multi-head self-attention across the T frames at one token position.
* Each pool has its own top-k router. Load balancing uses no auxiliary loss: a per-expert
  routing bias is nudged after every step (DeepSeek-V3 style).
* The up-projection is zero-initialised, so training starts from the unchanged CLIP.

Trainable parameters: the adapters, a per-frame temporal embedding and the linear head.
The clip score is the linear head applied to the time-averaged CLIP pooled features.

The module attribute names (``backbone``, ``head``, ``vit_layer``, ``st_adapter``, ``orig``,
...) match the ``STadapter_moe`` detector of the DeepfakeBench fork this code comes from, so
checkpoints trained there load with ``strict=True``.
"""

import logging
import math
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint
from transformers import CLIPModel

from trainer.metrics.base_metrics_class import calculate_metrics_for_train

logger = logging.getLogger(__name__)


def _infer_num_frames(bt: int, t: int) -> int:
    """Frame count used to fold a (B*T) batch back into (B, T).

    When B*T is not a multiple of the configured clip length, fall back to the first
    candidate that divides it (1 always does).
    """
    if bt % t == 0:
        return t
    for cand in (t, t // 2, t * 2, 8, 16, 32, 4, 2, 1):
        if cand > 0 and bt % cand == 0:
            return cand
    return 1


# ---------------------------------------------------------------------------------------
# Temporal embedding
# ---------------------------------------------------------------------------------------
class CLIPVisionEmbeddingsWithTemporal(nn.Module):
    """Wrap the HF CLIP vision embeddings and add a learnable per-frame embedding."""

    def __init__(self, orig_embeddings: nn.Module, num_frames: int):
        super().__init__()
        self.orig = orig_embeddings
        self.num_frames = num_frames
        dim = orig_embeddings.class_embedding.shape[-1]
        # (1, T, 1, C), broadcast over tokens. Zero init keeps CLIP unchanged at start.
        self.temporal_embedding = nn.Parameter(torch.zeros(1, num_frames, 1, dim))

    def forward(self, pixel_values: torch.Tensor, interpolate_pos_encoding=None, **kwargs):
        # pixel_values: (B*T, 3, H, W).
        # transformers < 4.45 does not accept `interpolate_pos_encoding`; only pass it when set.
        if interpolate_pos_encoding:
            x = self.orig(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        else:
            x = self.orig(pixel_values)  # (B*T, N, C)
        bt, n, c = x.shape
        t = _infer_num_frames(bt, self.num_frames)
        b = bt // t

        x = x.view(b, t, n, c)
        if t != self.num_frames:
            # Clip length differs from training: interpolate (1, T0, 1, C) -> (1, t, 1, C).
            temp_emb = self.temporal_embedding.permute(0, 3, 1, 2)
            temp_emb = F.interpolate(temp_emb, size=(t, 1), mode='bilinear', align_corners=False)
            x = x + temp_emb.permute(0, 2, 3, 1)
        else:
            x = x + self.temporal_embedding
        return x.view(bt, n, c)


def add_temporal_embedding_to_clip(vision_model, num_frames: int):
    vision_model.embeddings = CLIPVisionEmbeddingsWithTemporal(vision_model.embeddings, num_frames)
    return vision_model


# ---------------------------------------------------------------------------------------
# Experts
# ---------------------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.capture_attn = False
        self.last_attn = None

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        self.last_attn = attn.detach() if self.capture_attn else None

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SpatialAttention(nn.Module):
    """Self-attention across the tokens of each frame. Input/output: (N, B*T, C)."""

    def __init__(self, dim, num_heads, num_frames):
        super().__init__()
        self.attn = Attention(dim, num_heads)
        self.num_frames = num_frames

    def forward(self, x, num_frames=None):
        t = num_frames if num_frames is not None else self.num_frames
        x = rearrange(x, 'n (b t) c -> (b t) n c', t=t)
        x = self.attn(x)
        return rearrange(x, '(b t) n c -> n (b t) c', t=t)

    def enable_attention_capture(self, enable: bool = True):
        self.attn.capture_attn = enable

    def get_last_attention(self):
        return self.attn.last_attn


class TemporalAttention(nn.Module):
    """Self-attention across the frames at each token position. Input/output: (N, B*T, C)."""

    def __init__(self, dim, num_heads, num_frames):
        super().__init__()
        self.attn = Attention(dim, num_heads)
        self.num_frames = num_frames

    def forward(self, x, num_frames=None):
        n = x.shape[0]
        t = num_frames if num_frames is not None else self.num_frames
        x = rearrange(x, 'n (b t) c -> (b n) t c', t=t)
        x = self.attn(x)
        return rearrange(x, '(b n) t c -> n (b t) c', t=t, n=n)

    def enable_attention_capture(self, enable: bool = True):
        self.attn.capture_attn = enable

    def get_last_attention(self):
        return self.attn.last_attn


# ---------------------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------------------
# Set while an adapter runs inside torch.utils.checkpoint, so that the recomputed forward
# does not update the routing bias / statistics a second time.
_CHECKPOINT_RECOMPUTING = False


class AuxiliaryLossFreeRouter(nn.Module):
    """Top-k router balanced by a per-expert bias instead of an auxiliary loss (DeepSeek-V3).

    The bias only affects which experts are selected; the mixing weights are a softmax over
    the un-biased gate logits of the selected experts, so the gate still receives gradients.
    """

    def __init__(self, dim, num_experts, k=2, bias_update_speed=0.0001, expert_dropout=0.0):
        super().__init__()
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.k = k
        self.num_experts = num_experts
        self.bias_update_speed = bias_update_speed
        self.expert_dropout = expert_dropout
        self.register_buffer('bias', torch.zeros(num_experts))

        # Routing statistics (for logging only)
        self.register_buffer('expert_counts', torch.zeros(num_experts))
        self.register_buffer('total_tokens', torch.tensor(0.0))

    def forward(self, x, cached_indices=None):
        """
        Args:
            x: (N, BT, C) or (N, C).
            cached_indices: expert indices computed earlier for the same input. When given,
                they are reused (deterministic recomputation under gradient checkpointing)
                and only the weights are recomputed.
        Returns:
            weights (..., k) and indices (..., k).
        """
        original_shape = x.shape
        if len(x.shape) == 3:
            N, BT, C = x.shape
            x_flat = x.reshape(-1, C)
        else:
            x_flat = x

        logits = self.gate(x_flat)  # (N*BT, E)

        if cached_indices is not None:
            indices = cached_indices
            indices_flat = indices.reshape(-1, self.k) if len(x.shape) == 3 else indices
        else:
            routing_logits = logits + self.bias.detach().clone().view(1, -1)

            # Expert dropout: mask whole experts before top-k selection.
            if self.training and self.expert_dropout > 0:
                drop_mask = torch.rand(self.num_experts, device=logits.device) > self.expert_dropout
                if drop_mask.sum().item() < self.k:  # keep at least k experts
                    drop_mask = torch.ones(self.num_experts, device=logits.device, dtype=torch.bool)
                routing_logits = routing_logits.masked_fill(~drop_mask.view(1, -1), float('-inf'))

            _, indices = torch.topk(routing_logits, self.k, dim=-1)  # (N*BT, k)
            indices_flat = indices

            if self.training and not _CHECKPOINT_RECOMPUTING:
                self.update_bias(indices_flat)
                self.update_routing_stats(indices_flat)

        selected_logits = torch.gather(logits, 1, indices_flat)
        weights = F.softmax(selected_logits, dim=-1)  # (N*BT, k)

        if len(original_shape) == 3:
            weights = weights.reshape(N, BT, self.k)
            if cached_indices is None:
                indices = indices.reshape(N, BT, self.k)
        return weights, indices

    @torch.no_grad()
    def update_bias(self, indices):
        """Lower the bias of overloaded experts and raise it for underloaded ones."""
        flat_indices = indices.flatten()
        counts = torch.bincount(flat_indices, minlength=self.num_experts).float()
        expected = flat_indices.size(0) / self.num_experts
        self.bias[counts > expected] -= self.bias_update_speed
        self.bias[counts < expected] += self.bias_update_speed

    @torch.no_grad()
    def update_routing_stats(self, indices):
        flat_indices = indices.flatten()
        self.expert_counts += torch.bincount(flat_indices, minlength=self.num_experts).float()
        self.total_tokens += flat_indices.size(0)

    def get_routing_ratios(self):
        """Share of routed tokens per expert, in percent (None before any training step)."""
        if self.total_tokens > 0:
            return (self.expert_counts / self.total_tokens * 100).cpu().numpy()
        return None

    def reset_stats(self):
        self.expert_counts.zero_()
        self.total_tokens.zero_()


# ---------------------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------------------
class DecoupledSTMoEAdapter(nn.Module):
    """Bottleneck adapter with separate spatial and temporal expert pools (additive fusion)."""

    def __init__(self, input_dim, adapter_dim, num_frames, num_experts=4, k=2, num_heads=8,
                 expert_dropout=0.0, bias_update_speed=0.0001):
        super().__init__()
        self.num_frames = num_frames
        self.adapter_dim = adapter_dim
        self.num_experts = num_experts
        self.k = k
        self.expert_dropout = expert_dropout
        self._capture_attn = False
        self._last_hw = None
        self._last_t = None
        self._last_bt = None
        self._last_n = None
        self._last_spatial_indices = None
        self._last_temporal_indices = None

        # NOTE: keep the construction order below. It fixes the random initialisation for a
        # given seed and the state_dict layout of released checkpoints.
        self.down = nn.Linear(input_dim, adapter_dim)
        self.up = nn.Linear(adapter_dim, input_dim)

        # Depth-wise 3D conv positional embedding. It is NOT used in forward (disabled in the
        # final model) but kept so that checkpoints load strictly and seeded initialisation
        # of the layers below is unchanged.
        self.pos_embed = nn.Conv3d(
            in_channels=adapter_dim, out_channels=adapter_dim,
            kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=adapter_dim,
        )

        self.s_experts = nn.ModuleList([
            SpatialAttention(adapter_dim, num_heads=num_heads, num_frames=num_frames)
            for _ in range(num_experts)
        ])
        self.t_experts = nn.ModuleList([
            TemporalAttention(adapter_dim, num_heads=num_heads, num_frames=num_frames)
            for _ in range(num_experts)
        ])

        self.router_spatial = AuxiliaryLossFreeRouter(
            adapter_dim, num_experts, k=k, expert_dropout=expert_dropout, bias_update_speed=bias_update_speed)
        self.router_temporal = AuxiliaryLossFreeRouter(
            adapter_dim, num_experts, k=k, expert_dropout=expert_dropout, bias_update_speed=bias_update_speed)

        self.s_ln = nn.LayerNorm(adapter_dim)
        self.t_ln = nn.LayerNorm(adapter_dim)

        self.gelu1 = nn.GELU()
        self.gelu = nn.GELU()
        self.gelu2 = nn.GELU()

    def enable_attention_capture(self, enable: bool = True):
        self._capture_attn = enable
        for expert in self.s_experts:
            expert.enable_attention_capture(enable)
        for expert in self.t_experts:
            expert.enable_attention_capture(enable)

    def _clear_last_attention(self):
        if not self._capture_attn:
            return
        for expert in list(self.s_experts) + list(self.t_experts):
            expert.attn.last_attn = None

    def run_moe(self, x, router, experts, cached_indices=None, num_frames=None):
        """Sparse MoE: run only the experts selected by at least one token.

        Each selected expert attends over the full input (attention needs the whole
        frame / clip); its output is weighted per token by the router weight, 0 for tokens
        that did not select it.

        Args:
            x: (N, BT, C).
            cached_indices: optional routing indices to reuse (gradient checkpointing).
        Returns:
            output (N, BT, C) and the routing indices (N, BT, k).
        """
        t = num_frames if num_frames is not None else self.num_frames
        weights, indices = router(x, cached_indices=cached_indices)

        output = torch.zeros_like(x)
        for expert_idx in torch.unique(indices).sort().values.tolist():
            mask = (indices == expert_idx)  # (N, BT, k)
            if not mask.any():
                continue
            expert_out = experts[expert_idx](x, num_frames=t)  # (N, BT, C)
            relevant_weights = (weights * mask.float()).sum(dim=-1, keepdim=True)  # (N, BT, 1)
            output += expert_out * relevant_weights
        return output, indices

    def _project_down(self, x):
        """Down-projection + GELU, (N, BT, C) -> (N, BT, d)."""
        # (the disabled `pos_embed` would be applied to the patch tokens after this)
        return self.gelu1(self.down(x))

    def forward(self, x, cached_spatial_indices=None, cached_temporal_indices=None, num_frames=None):
        """x: (N, BT, C) with N = H*W + 1 (CLS first) and BT = batch * frames."""
        n, bt, _ = x.shape
        x_in = x
        t = _infer_num_frames(bt, num_frames if num_frames is not None else self.num_frames)
        # side of the patch grid, used by the attention-map helpers
        self._last_hw, self._last_bt, self._last_n, self._last_t = round(math.sqrt(n - 1)), bt, n, t
        self._clear_last_attention()

        x = self._project_down(x)

        feat_s, spatial_indices = self.run_moe(
            self.s_ln(x), self.router_spatial, self.s_experts, cached_spatial_indices, num_frames=t)
        feat_t, temporal_indices = self.run_moe(
            self.t_ln(x), self.router_temporal, self.t_experts, cached_temporal_indices, num_frames=t)

        x = self.gelu(x + feat_s + feat_t)  # additive fusion
        x = self.gelu2(self.up(x))
        x = x + x_in

        self._last_spatial_indices = spatial_indices
        self._last_temporal_indices = temporal_indices
        return x

    def get_expert_attention_maps(self, average_time: bool = True, normalize: bool = True):
        """Per-expert attention maps from the last forward (needs attention capture enabled).

        Spatial: CLS-to-patch attention, (B, H, W) or (B, T, H, W) if average_time=False.
        Temporal: frame-to-frame attention averaged over tokens, (B, T, T).
        """
        if not self._capture_attn or self._last_hw is None or self._last_t is None or self._last_bt is None:
            return None

        t, bt, n, h = self._last_t, self._last_bt, self._last_n, self._last_hw
        b = bt // t if t > 0 else bt

        def _minmax(a):
            lo = a.amin(dim=(-2, -1), keepdim=True)
            hi = a.amax(dim=(-2, -1), keepdim=True)
            return (a - lo) / (hi - lo + 1e-6)

        spatial_maps = {}
        for idx, expert in enumerate(self.s_experts):
            attn = expert.get_last_attention()  # (BT, heads, N, N)
            if attn is None:
                spatial_maps[idx] = None
                continue
            cls_to_patch = attn.mean(dim=1)[:, 0, 1:]
            if cls_to_patch.shape[-1] != h * h:
                spatial_maps[idx] = None
                continue
            cls_to_patch = cls_to_patch.view(b, t, h, h)
            if average_time:
                cls_to_patch = cls_to_patch.mean(dim=1)
            if normalize:
                cls_to_patch = _minmax(cls_to_patch)
            spatial_maps[idx] = cls_to_patch.detach().cpu()

        temporal_maps = {}
        for idx, expert in enumerate(self.t_experts):
            attn = expert.get_last_attention()  # (B*N, heads, T, T)
            if attn is None or n is None:
                temporal_maps[idx] = None
                continue
            attn_mean = attn.mean(dim=1).view(b, n, t, t).mean(dim=1)
            if normalize:
                attn_mean = _minmax(attn_mean)
            temporal_maps[idx] = attn_mean.detach().cpu()

        return {'spatial': spatial_maps, 'temporal': temporal_maps}

    def get_routing_ratios(self):
        return {
            'spatial': self.router_spatial.get_routing_ratios(),
            'temporal': self.router_temporal.get_routing_ratios(),
        }

    def reset_routing_stats(self):
        self.router_spatial.reset_stats()
        self.router_temporal.reset_stats()


class AdapterWrapper(nn.Module):
    """Run a CLIP encoder layer, then the ST-MoE adapter on its output."""

    def __init__(self, vit_layer, st_adapter, use_checkpoint=False, adapter_dropout_prob=0.0):
        super().__init__()
        self.vit_layer = vit_layer
        self.st_adapter = st_adapter
        self.use_checkpoint = use_checkpoint
        self.adapter_dropout_prob = adapter_dropout_prob

    def _should_drop_adapter(self, device):
        """Adapter dropout: skip the whole adapter for this step with probability p."""
        if not self.training or self.adapter_dropout_prob <= 0.0:
            return False
        return torch.rand((), device=device) < self.adapter_dropout_prob

    def forward(self, hidden_states, *args, **kwargs):
        # HF encoder layers return a tensor or a tuple depending on the transformers
        # version; keep the same structure on the way out.
        outputs = self.vit_layer(hidden_states, *args, **kwargs)
        if isinstance(outputs, (tuple, list)):
            hidden_states_out, remaining_outputs, return_tuple_like = outputs[0], tuple(outputs[1:]), True
        else:
            hidden_states_out, remaining_outputs, return_tuple_like = outputs, (), False

        if hidden_states_out.dim() != 3:
            return outputs

        # (B, N, C) -> (N, B, C) for the adapter
        hidden_states_out = hidden_states_out.permute(1, 0, 2)

        if self._should_drop_adapter(hidden_states_out.device):
            adapted_hidden_states = hidden_states_out
        elif self.use_checkpoint and self.training:
            # Route once without gradients (this also updates the routing bias / stats),
            # then run the adapter under checkpointing with those indices, so the backward
            # recomputation selects exactly the same experts. Weights are recomputed with
            # gradients inside the checkpoint.
            with torch.no_grad():
                self._precompute_routing(hidden_states_out)
            adapted_hidden_states = checkpoint(
                self._checkpoint_adapter_forward,
                hidden_states_out,
                self.st_adapter._last_spatial_indices,
                self.st_adapter._last_temporal_indices,
                use_reentrant=False,
            )
        else:
            adapted_hidden_states = self.st_adapter(hidden_states_out)

        adapted_hidden_states = adapted_hidden_states.permute(1, 0, 2)
        if return_tuple_like:
            return (adapted_hidden_states,) + remaining_outputs
        return adapted_hidden_states

    def _precompute_routing(self, hidden_states_out):
        """Compute (and cache) routing indices for both pools; updates bias and stats."""
        adapter = self.st_adapter
        x = adapter._project_down(hidden_states_out)
        _, spatial_indices = adapter.router_spatial(adapter.s_ln(x))
        adapter._last_spatial_indices = spatial_indices.detach()
        _, temporal_indices = adapter.router_temporal(adapter.t_ln(x))
        adapter._last_temporal_indices = temporal_indices.detach()

    def _checkpoint_adapter_forward(self, hidden_states_out, spatial_indices, temporal_indices):
        global _CHECKPOINT_RECOMPUTING
        _CHECKPOINT_RECOMPUTING = True
        try:
            return self.st_adapter(
                hidden_states_out,
                cached_spatial_indices=spatial_indices,
                cached_temporal_indices=temporal_indices,
            )
        finally:
            _CHECKPOINT_RECOMPUTING = False


# ---------------------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------------------
def get_clip_visual(model_name: str):
    """Load the CLIP vision tower from a HF hub id or a local snapshot directory."""
    return CLIPModel.from_pretrained(model_name).vision_model


class MoSTE(nn.Module):
    """CLIP ViT + spatio-temporal MoE adapters + linear head (real=0 / fake=1)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_frames = config.get('num_frames', 8)
        clip_size = config.get('clip_size')
        if clip_size is not None and clip_size != self.num_frames:
            logger.warning('num_frames (%d) != clip_size (%d): the temporal embedding will be '
                           'interpolated to the clip length.', self.num_frames, clip_size)
        self.use_gradient_checkpointing = config.get('gradient_checkpointing', False)

        self.backbone = self.build_backbone(config)
        self.backbone = add_temporal_embedding_to_clip(self.backbone, self.num_frames)
        self.head = nn.Linear(self.backbone.config.hidden_size, 2)
        self.loss_func = nn.CrossEntropyLoss()
        self._log_parameter_counts()

    def build_backbone(self, config):
        backbone = get_clip_visual(config.get('pretrained', 'openai/clip-vit-large-patch14'))

        # Freeze CLIP. The CLIP position embeddings stay frozen as well.
        for param in backbone.parameters():
            param.requires_grad = False

        input_dim = backbone.config.hidden_size
        use_checkpoint = config.get('gradient_checkpointing', False)
        adapter_dropout_prob = config.get('adapter_dropout_prob', 0.0)
        total_layers = len(backbone.encoder.layers)
        skip_last_n = max(0, min(config.get('skip_last_n_adapter_layers', 0), total_layers))

        for i, layer in enumerate(backbone.encoder.layers):
            if i >= total_layers - skip_last_n:
                continue
            st_adapter = DecoupledSTMoEAdapter(
                input_dim,
                config.get('adapter_dim', 64),
                config.get('num_frames', 8),
                num_experts=config.get('num_experts', 4),
                k=config.get('top_k', 1),
                expert_dropout=config.get('expert_dropout', 0.0),
                bias_update_speed=config.get('bias_update_speed', 0.0001),
            )
            # Zero-init the up-projection: each adapter starts as the identity.
            nn.init.constant_(st_adapter.up.weight, 0)
            nn.init.constant_(st_adapter.up.bias, 0)
            backbone.encoder.layers[i] = AdapterWrapper(
                layer, st_adapter, use_checkpoint=use_checkpoint, adapter_dropout_prob=adapter_dropout_prob)

        for name, param in backbone.named_parameters():
            if 'st_adapter' in name:
                param.requires_grad = True
        if use_checkpoint:
            logger.info('Gradient checkpointing enabled for the ST-MoE adapters.')
        return backbone

    def _log_parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info('Parameters: total %s | trainable %s (%.4f%%)',
                    f'{total:,}', f'{trainable:,}', 100.0 * trainable / total)

    # ---- DeepfakeBench detector interface -------------------------------------------------
    def features(self, data_dict: dict) -> torch.Tensor:
        x = data_dict['image']
        if x.dim() == 5:  # video clip: (B, T, C, H, W)
            b, t, c, h, w = x.shape
            feat = self.backbone(x.view(b * t, c, h, w))['pooler_output']
            return feat.view(b, t, -1).mean(dim=1)  # temporal average pooling
        return self.backbone(x)['pooler_output']

    def classifier(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)

    def get_losses(self, data_dict: dict, pred_dict: dict) -> dict:
        return {'overall': self.loss_func(pred_dict['cls'], data_dict['label'])}

    def get_train_metrics(self, data_dict: dict, pred_dict: dict) -> dict:
        auc, eer, acc, ap = calculate_metrics_for_train(data_dict['label'].detach(), pred_dict['cls'].detach())
        return {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap}

    def forward(self, data_dict: dict, inference=False) -> dict:
        features = self.features(data_dict)
        pred = self.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred, 'prob': prob, 'feat': features}

    # ---- Analysis helpers ---------------------------------------------------------------
    def _adapter_layers(self):
        return [layer for layer in self.backbone.encoder.layers if isinstance(layer, AdapterWrapper)]

    def log_routing_stats(self, epoch):
        """Log the share of tokens routed to each expert since the last call, then reset."""
        is_main = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        if is_main:
            lines = [f'Expert routing statistics - epoch {epoch}']
            for i, layer in enumerate(self.backbone.encoder.layers):
                if not isinstance(layer, AdapterWrapper):
                    continue
                stats = layer.st_adapter.get_routing_ratios()
                for kind in ('spatial', 'temporal'):
                    if stats[kind] is not None:
                        ratios = ' | '.join(f'E{j}: {r:5.2f}%' for j, r in enumerate(stats[kind]))
                        lines.append(f'  layer {i:2d} {kind:8s} {ratios}')
            logger.info('\n'.join(lines))
        self.reset_routing_stats()

    def reset_routing_stats(self):
        for layer in self._adapter_layers():
            layer.st_adapter.reset_routing_stats()

    def enable_attention_capture(self, enable: bool = True):
        """Store expert attention maps during the next forward passes (for visualisation)."""
        for layer in self._adapter_layers():
            layer.st_adapter.enable_attention_capture(enable)

    def get_last_attention_maps(self, average_time: bool = True, normalize: bool = True):
        """List (one per adapter layer) of {'spatial': {expert: map}, 'temporal': {...}}."""
        return [layer.st_adapter.get_expert_attention_maps(average_time=average_time, normalize=normalize)
                for layer in self._adapter_layers()]

    def save_expert_attention_maps(self, out_dir: str, prefix: str = 'attn', sample_idx: int = 0,
                                   average_time: bool = True, normalize: bool = True):
        """Save the maps of the last forward as PNGs (call enable_attention_capture() first)."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        os.makedirs(out_dir, exist_ok=True)
        for layer_idx, layer_attn in enumerate(self.get_last_attention_maps(average_time, normalize)):
            if layer_attn is None:
                continue
            for kind, cmap in (('spatial', 'inferno'), ('temporal', 'viridis')):
                for expert_idx, attn_map in (layer_attn.get(kind) or {}).items():
                    if attn_map is None:
                        continue
                    heat = attn_map[sample_idx]
                    if heat.dim() == 3:  # (T, H, W) when average_time=False: plot the time mean
                        heat = heat.mean(dim=0)
                    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
                    ax.imshow(heat, cmap=cmap)
                    ax.axis('off')
                    fig.tight_layout()
                    fig.savefig(os.path.join(
                        out_dir, f'{prefix}_layer{layer_idx:02d}_{kind}_expert{expert_idx:02d}.png'))
                    plt.close(fig)
