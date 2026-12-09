# Vendored from LeRobot 0.6.0 (Apache-2.0, Copyright 2024 The HuggingFace Inc. team; LICENSE in this folder).
# Only the nn.Module classes are kept; the Policy wrapper classes (PreTrainedPolicy, hub I/O) are removed and the
# lerobot-internal imports are replaced by ./_shim.py. The model code below is unchanged.
"""Constants and helpers the vendored LeRobot model classes import (copied from lerobot.utils.constants and
lerobot.policies.utils), plus a minimal feature type and config builder replacing LeRobot's config classes."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

ACTION = "action"
OBS_STATE = "observation.state"
OBS_ENV_STATE = "observation.environment_state"
OBS_IMAGES = "observation.images"


def get_device_from_parameters(module: nn.Module) -> torch.device:
    """Get a module's device by checking one of its parameters.

    Note: assumes that all parameters have the same device
    """
    return next(iter(module.parameters())).device


def get_dtype_from_parameters(module: nn.Module) -> torch.dtype:
    """Get a module's parameter dtype by checking one of its parameters.

    Note: assumes that all parameters have the same dtype.
    """
    return next(iter(module.parameters())).dtype


def get_output_shape(module: nn.Module, input_shape: tuple) -> tuple:
    """
    Calculates the output shape of a PyTorch module given an input shape.

    Args:
        module (nn.Module): a PyTorch module
        input_shape (tuple): A tuple representing the input shape, e.g., (batch_size, channels, height, width)

    Returns:
        tuple: The output shape of the module.
    """
    dummy_input = torch.zeros(size=input_shape)
    with torch.inference_mode():
        output = module(dummy_input)
    return tuple(output.shape)




@dataclass
class Feature:
    """Stand-in for lerobot.configs.types.PolicyFeature: the models only read `.shape`."""
    shape: tuple[int, ...]


@dataclass
class _Features:
    image_features: dict[str, Feature] = field(default_factory=dict)
    robot_state_feature: Feature | None = None
    env_state_feature: Feature | None = None
    action_feature: Feature | None = None


@dataclass
class ACTConfigLite(_Features):
    """The fields of lerobot ACTConfig that the ACT nn.Module reads. Defaults = LeRobot 0.6.0's, except chunk_size
    (16 = the GR00T-H horizon here, instead of 100)."""
    n_obs_steps: int = 1
    chunk_size: int = 16
    n_action_steps: int = 16
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: int = False
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4
    dropout: float = 0.1
    kl_weight: float = 10.0


@dataclass
class DiffusionConfigLite(_Features):
    """The fields of lerobot DiffusionConfig that the diffusion nn.Modules read. Defaults = LeRobot 0.6.0's, except
    horizon 16 / n_action_steps 8 (the GR00T-H horizon here, instead of 64 / 32) and an explicit 208 x 208 crop of the
    224 x 224 input (LeRobot's crop_ratio 1.0 default would not crop)."""
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    vision_backbone: str = "resnet18"
    resize_shape: tuple[int, int] | None = None
    crop_shape: tuple[int, int] | None = (208, 208)
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    use_group_norm: bool = False
    spatial_softmax_num_keypoints: int = 32
    use_separate_rgb_encoder_per_camera: bool = True
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True
    noise_scheduler_type: str = "DDPM"
    num_train_timesteps: int = 100
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    clip_sample: bool = True
    clip_sample_range: float = 1.0
    num_inference_steps: int | None = None
    compile_model: bool = False
    compile_mode: str = "reduce-overhead"
    do_mask_loss_for_padding: bool = False
