"""Dp-VLA backbone -- pure architecture.

Ported from official HDP-navsim repository.
Stateless backbone exposing:
- encode
- decode
- forward
- generate
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Union

import torch
import torch.nn as nn

from .configuration_dp_vla import DpVlaConfig
from .dit.decoder import CustomDiT
from .diffusion_utils.dpm_solver_pytorch import model_wrapper

logger = logging.getLogger(__name__)


@dataclass
class DpVlaEncoderOutput:
    last_hidden_state: torch.FloatTensor
    attention_mask: torch.LongTensor


@dataclass
class DpVlaModelOutput:
    prediction: torch.FloatTensor

    @property
    def noise_pred(self) -> torch.FloatTensor:
        return self.prediction

    encoder_hidden_states: Optional[torch.FloatTensor] = None
    attention_mask: Optional[torch.LongTensor] = None


class LightweightContextEncoder(nn.Module):
    """Lightweight context encoder fallback for simple baseline inputs."""

    def __init__(self, hidden_size: int = 1024, in_dim: int = 7):
        super().__init__()
        self.ego_proj = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Linear(256, hidden_size),
        )
        self.agent_proj = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Linear(256, hidden_size),
        )
        self.map_proj = nn.Sequential(
            nn.Linear(2, 256),
            nn.GELU(),
            nn.Linear(256, hidden_size),
        )

    def forward(self, ego, agents=None, map_lines=None, agent_mask=None, map_mask=None, map_point_mask=None):
        B = ego.shape[0]
        # Summarize ego trajectory over time
        ego_tokens = self.ego_proj(ego).mean(dim=1, keepdim=True)  # (B, 1, hidden_size)

        tokens = [ego_tokens]
        masks = [torch.ones((B, 1), dtype=torch.bool, device=ego.device)]

        if agents is not None and agents.numel() > 0:
            ag_tokens = self.agent_proj(agents).mean(dim=2)  # (B, N_ag, hidden_size)
            tokens.append(ag_tokens)
            if agent_mask is not None:
                masks.append(~agent_mask)
            else:
                masks.append(torch.ones(ag_tokens.shape[:2], dtype=torch.bool, device=ego.device))

        if map_lines is not None and map_lines.numel() > 0:
            # Padding coordinates are data, not sentinels.  Sanitise them
            # before the projection so masked NaNs cannot poison a pooled map
            # token or its gradients.
            map_features = self.map_proj(torch.nan_to_num(map_lines))
            if map_point_mask is not None:
                point_valid = ~map_point_mask.to(dtype=torch.bool)
                valid = point_valid.unsqueeze(-1).to(map_features.dtype)
                map_tokens = (map_features * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1.0)
            else:
                point_valid = torch.ones(map_lines.shape[:-1], dtype=torch.bool, device=ego.device)
                map_tokens = map_features.mean(dim=2)
            map_tokens = torch.nan_to_num(map_tokens)
            tokens.append(map_tokens)
            if map_mask is not None:
                masks.append((~map_mask.to(dtype=torch.bool)) & point_valid.any(dim=-1))
            else:
                masks.append(point_valid.any(dim=-1))

        cat_tokens = torch.cat(tokens, dim=1)
        cat_masks = torch.cat(masks, dim=1)
        return DpVlaEncoderOutput(last_hidden_state=cat_tokens, attention_mask=cat_masks)


class ClearanceMapEncoder(nn.Module):
    """Clearance-map encoder (2026-12-20).  The 2026-12-19 probe showed the trained scene encoder keeps only a coarse
    picture of the coastline (clearance R^2 0.60 vs 0.95 for a random encoder and 0.97 from the raw map), so this
    branch hands the denoiser the land geometry directly: a small CNN over the signed clearance raster to RAW land
    (buffer_rule.land_clearance_raster: 25 m cells, +-3 km, ego frame, + in water) -> 16 x 16 = 256 tokens of
    375 m x 375 m.  Input channels: clipped clearance, land indicator, near-land emphasis exp(-d/150 m), x, y.
    Mid-training feeds the batch's clear_sdf (land within --sdf-visible = 2 km, the map crop); inference_direct builds
    the same raster."""

    def __init__(self, hidden_size: int = 512, grid: int = 241, half_extent_m: float = 3000.0):
        super().__init__()
        self.grid, self.half_extent_m = int(grid), float(half_extent_m)

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.GroupNorm(8, o), nn.GELU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        self.cnn = nn.Sequential(blk(5, 32), blk(32, 64), blk(64, 128), blk(128, 256))   # 241 -> 121 -> 61 -> 31 -> 16
        side = self.grid
        for _ in range(4):
            side = (side + 1) // 2
        self.side = side
        self.n_tokens = side * side
        self.proj = nn.Sequential(nn.Linear(256, hidden_size), nn.LayerNorm(hidden_size))
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens, hidden_size))
        nn.init.trunc_normal_(self.pos, std=0.02)
        lin = torch.linspace(-1.0, 1.0, self.grid)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")          # row = local y, column = local x
        self.register_buffer("coords", torch.stack([xx, yy])[None], persistent=False)

    def forward(self, sdf: torch.Tensor) -> torch.Tensor:
        """sdf [B, S, S] metres (row = local y, column = local x) -> tokens [B, n_tokens, hidden]."""
        if sdf.shape[-2:] != (self.grid, self.grid):
            raise ValueError(f"clearance raster must be {self.grid}x{self.grid}, got {tuple(sdf.shape[-2:])}")
        d = torch.nan_to_num(sdf.float(), nan=self.half_extent_m)
        feats = torch.stack([d.clamp(-300.0, 1500.0) / 300.0, (d < 0).float(),
                             torch.exp(-d.clamp_min(0.0) / 150.0)], dim=1)
        x = torch.cat([feats, self.coords.expand(d.shape[0], -1, -1, -1).to(feats.dtype)], dim=1)
        x = self.cnn(x.to(self.proj[0].weight.dtype))
        return self.proj(x.flatten(2).transpose(1, 2)) + self.pos


def state_dict_has_land(state) -> bool:
    return any(".land_encoder." in k or k.startswith("land_encoder.") for k in state)


def state_dict_has_ego_size(state) -> bool:
    return any(".land_ego_size." in k or k.startswith("land_ego_size.") for k in state)


def ego_size_features(length_m: torch.Tensor, width_m: torch.Tensor) -> torch.Tensor:
    """(B,) hull length / beam in metres -> (B, 2) log-scaled features (0 at a 50 m x 10 m ship)."""
    L = torch.as_tensor(length_m).float().reshape(-1).clamp(1.0, 500.0)
    W = torch.as_tensor(width_m).float().reshape(-1).clamp(1.0, 80.0)
    return torch.stack([torch.log(L / 50.0), torch.log(W / 10.0)], dim=-1)


class EgoSizeEmbed(nn.Module):
    """Own-ship size input (perception audit 2026-12-23, issue P3): the required land clearance grows 7x with
    hull length (rule B 100 -> 756 m) but the encoder never saw the ship's size.  MLP on ego_size_features added to
    every ego token; the last layer starts at zero, so a model with the branch is identical to one without it."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, hidden_size))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.mlp(feats.to(self.mlp[0].weight.dtype)).unsqueeze(1)


class HighCapacityVectorSceneEncoder(nn.Module):
    """SOTA High-Capacity Vector Scene Transformer Encoder for non-image AIS + Map datasets.

    Replaces simple fallback encoders with a deep, hierarchical spatial-temporal
    Transformer backbone designed to match the representation capacity of VLM visual encoders.

    Key Innovations:
    1. Temporal 1D Transformer for Ego & Agent trajectory dynamic encoding.
    2. Point-Polyline Sub-graph Transformer for Coastline & Shallow map geometry.
    3. Type & Spatial Modality Embeddings.
    4. Multimodal Deep Scene Transformer (Heterogeneous Self-Attention over all scene tokens).
    """

    def __init__(
        self,
        hidden_size: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_obs_frames: int = 20,
        map_points: int = 20,
        in_dim: int = 7,
    ):
        super().__init__()
        self.hidden_size = hidden_size

        # --- 1. Ego Trajectory Sub-Encoder ---
        self.ego_feature_proj = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, hidden_size),
        )
        self.ego_pos_embed = nn.Parameter(torch.zeros(1, max_obs_frames, hidden_size))

        # --- 2. Agent Trajectory Sub-Encoder ---
        self.agent_feature_proj = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Linear(128, hidden_size),
        )
        self.agent_pos_embed = nn.Parameter(torch.zeros(1, max_obs_frames, hidden_size))
        agent_temporal_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.agent_temporal_transformer = nn.TransformerEncoder(
            agent_temporal_layer, num_layers=2, enable_nested_tensor=False
        )
        self.agent_temporal_pool = nn.AdaptiveAvgPool1d(4)

        # --- 3. Map Polyline Sub-Encoder ---
        self.map_feature_proj = nn.Sequential(
            nn.Linear(5, 128),
            nn.GELU(),
            nn.Linear(128, hidden_size),
        )
        self.map_pos_embed = nn.Parameter(torch.zeros(1, map_points, hidden_size))
        map_point_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.map_point_transformer = nn.TransformerEncoder(
            map_point_layer, num_layers=2, enable_nested_tensor=False
        )
        self.map_point_pool = nn.AdaptiveAvgPool1d(4)

        # --- 4. Goal Coordinate Projection MLP (2D -> hidden_size) ---
        self.goal_feature_proj = nn.Sequential(
            nn.Linear(2, 128),
            nn.GELU(),
            nn.Linear(128, hidden_size),
        )

        # --- 5. Modality / Type Embeddings ---
        # 0: Ego, 1: Agent, 2: Map
        self.type_embed = nn.Embedding(3, hidden_size)

        # --- 5. Multimodal Scene Transformer Backbone ---
        scene_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.scene_transformer = nn.TransformerEncoder(
            scene_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(hidden_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.ego_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.agent_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.map_pos_embed, std=0.02)

    def forward(
        self,
        ego: torch.Tensor,               # (B, T_obs, 7)
        agents: torch.Tensor = None,     # (B, N_ag, T_obs, 7)
        map_lines: torch.Tensor = None,  # (B, N_map, N_pts, 2)
        agent_mask: torch.Tensor = None, # (B, N_ag) True = padded/ignore
        map_mask: torch.Tensor = None,   # (B, N_map) True = padded/ignore
        goal: torch.Tensor = None,       # (B, 2) Relative 2D local goal coordinate
        map_point_mask: torch.Tensor = None,  # (B, N_map, N_pts) True = padded/ignore
        land_sdf: torch.Tensor = None,   # (B, 241, 241) clearance raster; required iff the model has a land encoder
        ego_size: torch.Tensor = None,   # (B, 2) ego_size_features(length, width); required iff the model has it
    ) -> DpVlaEncoderOutput:
        B, T_obs, _ = ego.shape
        device = ego.device

        # 1. Process Ego Tokens (T_obs tokens)
        ego_feat = self.ego_feature_proj(ego) + self.ego_pos_embed[:, :T_obs, :]
        ego_tokens = ego_feat + self.type_embed(torch.tensor(0, device=device))

        # Inject Goal Embedding into Ego Query Tokens
        if goal is not None and goal.numel() > 0:
            if goal.dim() == 2:
                goal_embed = self.goal_feature_proj(goal).unsqueeze(1)  # (B, 1, hidden_size)
            else:
                goal_embed = self.goal_feature_proj(goal)
            ego_tokens = ego_tokens + goal_embed

        size_enc = getattr(self, "land_ego_size", None)
        if size_enc is not None:
            if ego_size is None:
                raise ValueError("this checkpoint has an own-ship size input: pass ego_size="
                                 "ego_size_features(length_m, width_m) to the encoder")
            ego_tokens = ego_tokens + size_enc(ego_size.to(device)).to(ego_tokens.dtype)

        ego_mask = torch.ones((B, T_obs), dtype=torch.bool, device=device)

        tokens_list = [ego_tokens]
        masks_list = [ego_mask]

        # 2. Process Agent Tokens (N_ag * 4 sub-tokens)
        if agents is not None and agents.numel() > 0:
            N_ag, D_ag = agents.shape[1], agents.shape[-1]
            ag_flat = agents.view(B * N_ag, T_obs, D_ag)
            ag_feat = self.agent_feature_proj(ag_flat) + self.agent_pos_embed[:, :T_obs, :]
            ag_trans = self.agent_temporal_transformer(ag_feat)
            ag_pooled = self.agent_temporal_pool(ag_trans.transpose(1, 2)).transpose(1, 2)
            ag_tokens = ag_pooled.view(B, N_ag * 4, self.hidden_size) + self.type_embed(torch.tensor(1, device=device))

            if agent_mask is not None:
                ag_valid = (~agent_mask).repeat_interleave(4, dim=1)
            else:
                ag_valid = torch.ones((B, N_ag * 4), dtype=torch.bool, device=device)

            tokens_list.append(ag_tokens)
            masks_list.append(ag_valid)

        # 3. Process Map / Coastline Tokens (N_map * 4 sub-tokens)
        if map_lines is not None and map_lines.numel() > 0:
            N_map, N_pts, _ = map_lines.shape[1], map_lines.shape[2], map_lines.shape[3]
            map_flat = torch.nan_to_num(map_lines).view(B * N_map, N_pts, 2)

            delta = torch.zeros_like(map_flat)
            delta[:, 1:, :] = map_flat[:, 1:, :] - map_flat[:, :-1, :]
            dist = torch.norm(map_flat, dim=-1, keepdim=True)

            map_feats_5d = torch.cat([map_flat, delta, dist], dim=-1)
            map_proj = self.map_feature_proj(map_feats_5d) + self.map_pos_embed[:, :N_pts, :]
            if map_point_mask is None:
                point_padding = torch.zeros((B * N_map, N_pts), dtype=torch.bool, device=device)
            else:
                point_padding = map_point_mask.reshape(B * N_map, N_pts).to(dtype=torch.bool)
            all_padded_points = point_padding.all(dim=1)
            transformer_padding = point_padding.clone()
            if all_padded_points.any():
                transformer_padding[all_padded_points, 0] = False
            map_trans = self.map_point_transformer(map_proj, src_key_padding_mask=transformer_padding)
            map_trans = torch.nan_to_num(map_trans)
            valid_points = (~point_padding).unsqueeze(-1).to(map_trans.dtype)
            map_trans = map_trans * valid_points
            pooled_sum = self.map_point_pool((map_trans * valid_points).transpose(1, 2)).transpose(1, 2)
            pooled_count = self.map_point_pool(valid_points.transpose(1, 2)).transpose(1, 2)
            map_pooled = pooled_sum / pooled_count.clamp_min(1e-6)
            map_pooled = torch.nan_to_num(map_pooled)
            map_tokens = map_pooled.view(B, N_map * 4, self.hidden_size) + self.type_embed(torch.tensor(2, device=device))

            if map_mask is not None:
                poly_valid = (~map_mask).repeat_interleave(4, dim=1)
            else:
                poly_valid = torch.ones((B, N_map * 4), dtype=torch.bool, device=device)
            point_bin_valid = (pooled_count.squeeze(-1) > 0).view(B, N_map * 4)
            map_valid = poly_valid & point_bin_valid

            tokens_list.append(map_tokens)
            masks_list.append(map_valid)

        # 4. Multimodal Scene Transformer Backbone
        cat_tokens = torch.cat(tokens_list, dim=1)
        cat_valid = torch.cat(masks_list, dim=1)

        padding_mask = ~cat_valid
        all_padded = padding_mask.all(dim=1)
        if all_padded.any():
            padding_mask = padding_mask.clone()
            padding_mask[all_padded, 0] = False

        scene_tokens = self.scene_transformer(cat_tokens, src_key_padding_mask=padding_mask)
        scene_tokens = self.norm(scene_tokens)

        land_enc = getattr(self, "land_encoder", None)
        if land_enc is not None:
            if land_sdf is None:
                raise ValueError("this checkpoint has a clearance-map encoder: pass land_sdf (the 25 m / +-3 km "
                                 "clearance raster, buffer_rule.land_clearance_raster) to the encoder")
            land_tokens = land_enc(land_sdf).to(scene_tokens.dtype)
            scene_tokens = torch.cat([scene_tokens, land_tokens], dim=1)
            cat_valid = torch.cat([cat_valid, torch.ones(land_tokens.shape[:2], dtype=cat_valid.dtype,
                                                         device=cat_valid.device)], dim=1)
        return DpVlaEncoderOutput(last_hidden_state=scene_tokens, attention_mask=cat_valid)


class DpVlaModel(nn.Module):
    """Pure backbone of the Dp-VLA planner (official architecture)."""

    config_class = DpVlaConfig

    def __init__(self, config: DpVlaConfig) -> None:
        super().__init__()
        self.config = config

        # High-capacity Vector Scene Transformer Encoder for non-image AIS dataset pipeline
        self.fallback_encoder = HighCapacityVectorSceneEncoder(
            hidden_size=config.hidden_size,
            num_layers=6,
            num_heads=config.num_heads,
        )

        self.decoder = CustomDiT(
            num_actions=config.num_actions,
            dim_action=config.dim_action,
            dim_y=config.dim_y,
            hidden_size=config.hidden_size,
            depth=config.depth,
            num_heads=config.num_heads,
            mlp_ratio=config.mlp_ratio,
        )
        if getattr(config, "land_map", False):
            self.add_land_map()
        if getattr(config, "ego_size", False):
            self.add_ego_size()

    @property
    def has_land_map(self) -> bool:
        return getattr(self.fallback_encoder, "land_encoder", None) is not None

    @property
    def has_ego_size(self) -> bool:
        return getattr(self.fallback_encoder, "land_ego_size", None) is not None

    def add_ego_size(self) -> None:
        """Add the own-ship size input (EgoSizeEmbed, zero-initialised: exact identity at creation)."""
        if self.has_ego_size:
            return
        ref = next(self.parameters())
        self.fallback_encoder.land_ego_size = EgoSizeEmbed(self.config.hidden_size).to(ref.device)
        self.config.ego_size = True

    def add_land_map(self) -> None:
        """Add the clearance-map branch (ClearanceMapEncoder + a zero-gated land cross-attention in every DiT block).
        Exact identity at creation: the model's outputs do not change until the gates move.  Call after loading
        base weights (or before loading a land-map checkpoint)."""
        if self.has_land_map:
            return
        ref = next(self.parameters())
        self.fallback_encoder.land_encoder = ClearanceMapEncoder(self.config.hidden_size).to(ref.device)
        self.decoder.add_land(self.fallback_encoder.land_encoder.n_tokens)
        self.config.land_map = True

    def decode(
        self,
        action_with_noise: torch.Tensor,
        time: torch.Tensor,
        proprio: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        adapter: Optional[str] = None,
    ) -> torch.Tensor:
        """Single-step noise/x_start prediction."""
        return self.decoder(
            action_with_noise, time, proprio,
            encoder_hidden_states, attention_mask,
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        image_obs: Optional[torch.FloatTensor] = None,
        action_with_noise: Optional[torch.Tensor] = None,
        time: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        adapter: Optional[str] = None,
    ) -> DpVlaModelOutput:
        """One-shot encode + decode."""
        if encoder_hidden_states is None:
            encoder_outputs = self.fallback_encoder(input_ids)
            encoder_hidden_states = encoder_outputs.last_hidden_state
            attention_mask = encoder_outputs.attention_mask
        elif attention_mask is None:
            attention_mask = torch.ones(
                encoder_hidden_states.shape[:2],
                dtype=torch.bool, device=encoder_hidden_states.device,
            )

        prediction = self.decode(
            action_with_noise, time, proprio,
            encoder_hidden_states, attention_mask,
            adapter=adapter,
        )
        return DpVlaModelOutput(
            prediction=prediction,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
        )

    @torch.no_grad()
    def generate(
        self,
        *,
        diffusion_sde,
        encoder_hidden_states: torch.Tensor,
        proprio: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_actions: Optional[int] = None,
        dim_action: Optional[int] = None,
        steps: int = 10,
        sample_temperature: float = 0.5,
        cfg_scale: Optional[float] = None,
        use_base: bool = False,
        x0_guide=None,
    ) -> torch.Tensor:
        """Sample an action trajectory via iterative denoising using official DPM-Solver SDE.
        x0_guide: optional callable x0_hat -> x0_hat applied to every clean-trajectory prediction (x_start models), e.g.
        land-clearance guidance at sampling time (train_midtrain_v2 --guide-eval)."""
        if attention_mask is None:
            attention_mask = torch.ones(
                encoder_hidden_states.shape[:2],
                dtype=torch.bool, device=encoder_hidden_states.device,
            )
        num_actions = num_actions or self.config.num_actions
        dim_action = dim_action or self.config.dim_action

        def decoder_fn(x, t, **kwargs):
            out = self.decode(
                x, t, kwargs["y"], kwargs["c"], kwargs["c_mask"],
                adapter=None,
            )
            return x0_guide(out) if x0_guide is not None else out

        wrapped = model_wrapper(
            decoder_fn,
            diffusion_sde.sde,
            model_type=self.config.model_type,
            guidance_type="uncond",
            model_kwargs={
                "y": proprio,
                "c": encoder_hidden_states,
                "c_mask": attention_mask,
            },
        )

        B = encoder_hidden_states.shape[0]
        x_init = torch.randn(
            B, num_actions, dim_action, device=encoder_hidden_states.device,
        ) * sample_temperature
        return diffusion_sde.generate(x_init, wrapped, steps)
