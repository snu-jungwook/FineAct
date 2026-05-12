# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Tuple
import time
import numpy as np
import torch
import tree
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

from .action_head.flow_matching_action_head_flare_ae import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from .backbone import EagleBackbone
#from .diff_sit import SiT

BACKBONE_FEATURE_KEY = "backbone_features"
ACTION_KEY = "action_pred"
LOSS_KEY = "loss"
ERROR_MSG = "Error: unexpected input/output"
N_COLOR_CHANNELS = 3


# config
@dataclass
class GR00T_N1_5_Config(PretrainedConfig):
    model_type = "gr00t_n1_5"
    backbone_cfg: dict = field(init=False, metadata={"help": "Backbone configuration."})

    action_head_cfg: dict = field(init=False, metadata={"help": "Action head configuration."})

    action_horizon: int = field(init=False, metadata={"help": "Action horizon."})

    action_dim: int = field(init=False, metadata={"help": "Action dimension."})
    compute_dtype: str = field(default="float32", metadata={"help": "Compute dtype."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


# real model
class GR00T_N1_5(PreTrainedModel):
    supports_gradient_checkpointing = True
    config_class = GR00T_N1_5_Config
    """
    we expect the backbone output to have a key 'backbone_features' with shape (batch_size, n, hidden_size)
    here n is variable and can be e.g. time, 1 or user specified
    we expect the action head output to have a key 'action_pred' with shape (batch_size, time, action_dim) during inference time
    we expect these to have type BatchFeature, and they can of course have many other user specified keys too
    """

    def __init__(
        self,
        config: GR00T_N1_5_Config,
        local_model_path: str,
        action_head_update: dict = None,
    ):
        assert isinstance(config.backbone_cfg, dict)
        assert isinstance(config.action_head_cfg, dict)

        super().__init__(config)
        self.local_model_path = local_model_path

        self.backbone = EagleBackbone(**config.backbone_cfg)
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)

        if action_head_update is not None:
            for key, value in action_head_update.items():
                if isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        tmp_copy = getattr(action_head_cfg, key)
                        tmp_copy[sub_key] = sub_value
                        setattr(action_head_cfg, key, tmp_copy)
                else:
                    setattr(action_head_cfg, key, value)

        self.action_head = FlowmatchingActionHead(action_head_cfg)

        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.compute_dtype = config.compute_dtype

    def validate_inputs(self, inputs):
        # NOTE -- this should be handled internally by the model
        # however, doing that will likely be breaking changes -- so we'll need to do it after the deadline

        detected_error = False
        error_msg = ERROR_MSG
        if "action" in inputs:
            action = inputs["action"]
            type_ok = isinstance(action, torch.Tensor)
            shape_ok = (
                len(action.shape) == 3
                and action.shape[1] == self.action_horizon
                and action.shape[2] == self.action_dim
            )
            if not type_ok:
                error_msg += f"\n{action.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{action.shape=}"
                detected_error = True

        if "video" in inputs:
            video = inputs["video"]
            type_ok = isinstance(video, np.ndarray)
            dtype_ok = video.dtype == np.uint8
            shape_ok = len(video.shape) == 6 and video.shape[3] == N_COLOR_CHANNELS
            if not type_ok:
                error_msg += f"\n{type(video)=}"
                detected_error = True
            if not dtype_ok:
                error_msg += f"\n{video.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{video.shape=}"
                detected_error = True

        if detected_error:
            raise ValueError(error_msg)

    def validate_data(self, action_head_outputs, backbone_outputs, is_training):
        fail_backbone = (
            not isinstance(backbone_outputs, BatchFeature)
            or BACKBONE_FEATURE_KEY not in backbone_outputs
        )

        if fail_backbone:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(backbone_outputs, BatchFeature)=}"
            error_msg += f"\n{BACKBONE_FEATURE_KEY in backbone_outputs=}"
            error_msg += f"\n{backbone_outputs[BACKBONE_FEATURE_KEY].shape=}"
            raise ValueError(error_msg)

        fail_action_head = (not isinstance(action_head_outputs, BatchFeature)) or not (
            (
                LOSS_KEY in action_head_outputs and is_training
            )  # there might not be an action prediction during training
            or (
                ACTION_KEY in action_head_outputs
                and action_head_outputs[ACTION_KEY].shape[1] == self.action_horizon
                and action_head_outputs[ACTION_KEY].shape[2] == self.action_dim
            )
        )

        if fail_action_head:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(action_head_outputs, BatchFeature)=}"
            error_msg += f"\n{LOSS_KEY in action_head_outputs=}"
            error_msg += f"\n{action_head_outputs[ACTION_KEY].shape=}"
            error_msg += f"\n{self.action_horizon=}"
            error_msg += f"\n{self.action_dim=}"
            raise ValueError(error_msg)

    def forward(
        self,
        inputs: dict,
    ) -> BatchFeature:
        # ============================================================================ #
        # DEBUG: Print parameter indices and names for DDP debugging
        # ============================================================================ #
        """
        print("\n" + "="*80)
        print("MODEL PARAMETER INDICES AND NAMES (for DDP debugging)")
        print("="*80)
        trainable_count = 0
        frozen_count = 0
        for idx, (name, param) in enumerate(self.action_head.named_parameters()):
            grad_status = "✓ TRAIN" if param.requires_grad else "✗ FROZEN"
            if param.requires_grad:
                trainable_count += 1
            else:
                frozen_count += 1
            print(f"[{idx:3d}] {grad_status:10s} | {name:70s} | shape: {str(list(param.shape)):30s}")
        print("="*80)
        print(f"Total parameters: {trainable_count + frozen_count} | Trainable: {trainable_count} | Frozen: {frozen_count}")
        print("="*80 + "\n")
        
        # Check which components are defined in action_head
        
        print("\n" + "="*80)
        print("ACTION HEAD COMPONENTS CHECK")
        print("="*80)
        ah = self.action_head
        print(f"use_maetok: {ah.use_maetok if hasattr(ah, 'use_maetok') else 'N/A'}")
        if hasattr(ah, 'maetok'):
            maetok = ah.maetok
            print(f"  - MAETok defined: ✓")
            print(f"  - MAETok.use_action_input_in_maetok: {maetok.use_action_input_in_maetok}")
            print(f"  - MAETok.maetok_reconstruction_loss_lambda: {maetok.maetok_reconstruction_loss_lambda}")
            print(f"  - MAETok.maetok_action_loss_lambda: {maetok.maetok_action_loss_lambda}")
            print(f"  - MAETok has decoder: {hasattr(maetok, 'decoder')}")
            print(f"  - MAETok has aux_decoder: {hasattr(maetok, 'aux_decoder')}")
            print(f"  - MAETok has action_token_embedding: {hasattr(maetok, 'action_token_embedding')}")
            print(f"  - MAETok has action_to_encoder_proj: {hasattr(maetok, 'action_to_encoder_proj')}")
        else:
            print(f"  - MAETok defined: ✗")
        print(f"training_stage: {ah.training_stage if hasattr(ah, 'training_stage') else 'N/A'}")
        print("="*80 + "\n")
        """
        input_1 = {}
        input_1["state"] = inputs["state"][:, 0:1, :]
        input_1["state_mask"] = inputs["state_mask"][:, 0:1, :]
        input_1["segmentation_target"] = inputs["segmentation_target"]
        input_1["segmentation_target_mask"] = inputs["segmentation_target_mask"]
        input_1["has_real_action"] = inputs["has_real_action"]
        input_1["action"] = inputs["action"]
        input_1["action_mask"] = inputs["action_mask"]
        input_1["eagle_input_ids"] = inputs["eagle_input_ids"]
        input_1["eagle_attention_mask"] = inputs["eagle_attention_mask"]
        input_1["eagle_pixel_values"] = inputs["eagle_pixel_values"]
        input_1["eagle_image_sizes"] = inputs["eagle_image_sizes"]
        input_1["embodiment_id"] = inputs["embodiment_id"]

        input_2 = {}
        input_2["state"] = inputs["state"][:, 1:2, :]
        input_2["state_mask"] = inputs["state_mask"][:, 1:2, :]
        input_2["segmentation_target"] = inputs["segmentation_target"]
        input_2["segmentation_target_mask"] = inputs["segmentation_target_mask"]
        input_2["has_real_action"] = inputs["has_real_action"]
        input_2["action"] = inputs["action"]
        input_2["action_mask"] = inputs["action_mask"]
        input_2["eagle_input_ids"] = inputs["eagle2_input_ids"]
        input_2["eagle_attention_mask"] = inputs["eagle2_attention_mask"]
        input_2["eagle_pixel_values"] = inputs["eagle2_pixel_values"]
        input_2["eagle_image_sizes"] = inputs["eagle2_image_sizes"]
        input_2["embodiment_id"] = inputs["embodiment_id"]

        backbone_inputs, action_inputs = self.prepare_input(input_1)
        backbone_inputs_2, action_inputs_2 = self.prepare_input(input_2)
        backbone_outputs = self.backbone(backbone_inputs)
        if self.action_head.config.num_target_vision_tokens > 0:
            backbone_outputs_2 = self.backbone(backbone_inputs_2)
        else:
            backbone_outputs_2 = None
        #backbone_outputs_2 = self.backbone(backbone_inputs_2)
        action_head_outputs = self.action_head(backbone_outputs, action_inputs, backbone_outputs_2)

        self.validate_data(action_head_outputs, backbone_outputs, is_training=True)
        return action_head_outputs

    def get_action(
        self,
        inputs: dict,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        # Because the behavior of backbones remains the same for training and inference, we can use `forward` for backbones.
        backbone_outputs = self.backbone(backbone_inputs)
        action_head_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_head_outputs, backbone_outputs, is_training=False)
        return action_head_outputs
    
    def get_action_with_time_check(
        self,
        inputs: dict,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        start_time = time.perf_counter()
        backbone_outputs = self.backbone(backbone_inputs)
        action_head_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        end_time = time.perf_counter()
        self.validate_data(action_head_outputs, backbone_outputs, is_training=False)
        time_taken = end_time - start_time
        return action_head_outputs, time_taken

    def prepare_input(self, inputs) -> Tuple[BatchFeature, BatchFeature]:
        self.validate_inputs(inputs)
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        def to_device_with_maybe_dtype(x):
            # Only cast to self.compute_dtype if the tensor is floating
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.action_head.dtype)
            else:
                # Keep original dtype
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_maybe_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_maybe_dtype, action_inputs)
        return backbone_inputs, action_inputs

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, load_action_head: bool=True, **kwargs):
        tune_visual = kwargs.pop("tune_visual", True)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)

        print(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")
        print(f"Tune backbone vision tower: {tune_visual}")
        print(f"Tune backbone LLM: {tune_llm}")
        print(f"Tune action head projector: {tune_projector}")
        print(f"Tune action head DiT: {tune_diffusion_model}")

        vision_token_num = kwargs.pop("vision_token_num", 32)
        flare_loss_lambda = kwargs.pop("flare_loss_lambda", 0.2)
        flare_align_layers = kwargs.pop("flare_align_layers", 12)
        image_count = kwargs.pop("image_count", 1)
        resume = kwargs.pop("resume", False)
        video_only = kwargs.pop("video_only", False)

        # MAETok (Masked Autoencoder Tokenizer) parameters
        use_maetok = kwargs.pop("use_maetok", False)
        maetok_latent_dim = kwargs.pop("maetok_latent_dim", 1536)
        maetok_num_latent_tokens = kwargs.pop("maetok_num_latent_tokens", 128)
        maetok_encoder_num_layers = kwargs.pop("maetok_encoder_num_layers", 4)
        maetok_decoder_num_layers = kwargs.pop("maetok_decoder_num_layers", 4)
        maetok_aux_decoder_num_layers = kwargs.pop("maetok_aux_decoder_num_layers", 2)
        maetok_num_heads = kwargs.pop("maetok_num_heads", 8)
        maetok_mlp_ratio = kwargs.pop("maetok_mlp_ratio", 4.0)
        maetok_dropout = kwargs.pop("maetok_dropout", 0.0)
        maetok_max_num_decoder_tokens = kwargs.pop("maetok_max_num_decoder_tokens", 1000)
        maetok_enable_masking = kwargs.pop("maetok_enable_masking", True)
        maetok_mask_ratio = kwargs.pop("maetok_mask_ratio", (0.4, 0.6))
        maetok_mask_ratio_y = kwargs.pop("maetok_mask_ratio_y", None)
        maetok_reconstruction_loss_lambda = kwargs.pop("maetok_reconstruction_loss_lambda", 1.0)
        maetok_action_loss_lambda = kwargs.pop("maetok_action_loss_lambda", 1.0)
        maetok_action_token_dim = kwargs.pop("maetok_action_token_dim", 512)
        use_action_input_in_maetok = kwargs.pop("use_action_input_in_maetok", False)
        only_use_action_input_in_maetok = kwargs.pop("only_use_action_input_in_maetok", False)
        reasoning_loss_lambda = kwargs.pop("reasoning_loss_lambda", 0.2)
        # FAST tokenizer config
        fast_tokenizer_path = kwargs.pop("fast_tokenizer_path", "physical-intelligence/fast")
        fast_action_vocab_size = kwargs.pop("fast_action_vocab_size", 1024)
        
        # Two-stage training parameters
        training_stage = kwargs.pop("training_stage", "stage2")
        maetok_checkpoint_path = kwargs.pop("maetok_checkpoint_path", None)
        freeze_maetok_stage2 = kwargs.pop("freeze_maetok_stage2", False)
        
        # Time configuration for inputs
        maetok_input_time = kwargs.pop("maetok_input_time", "current")
        flare_input_time = kwargs.pop("flare_input_time", "future")

        # get the current model path being downloaded
        try:
            # NOTE(YL) This downloads the model to the local cache and returns the local path to the model
            # saved in ~/.cache/huggingface/hub/
            local_model_path = snapshot_download(pretrained_model_name_or_path, repo_type="model")
            # HFValidationError, RepositoryNotFoundError
        except (HFValidationError, RepositoryNotFoundError):
            print(
                f"Model not found or avail in the huggingface hub. Loading from local path: {pretrained_model_name_or_path}"
            )
            local_model_path = pretrained_model_name_or_path

        update_action_head_cfg = {}
        key_mapping = {}

        if load_action_head and not resume:
            update_action_head_cfg = {
                "num_target_vision_tokens": vision_token_num,
                "flare_loss_lambda": flare_loss_lambda,
                "flare_align_layers": flare_align_layers,
                "image_count": image_count,
                # MAETok configs
                "use_maetok": use_maetok,
                "maetok_latent_dim": maetok_latent_dim,
                "maetok_num_latent_tokens": maetok_num_latent_tokens,
                "maetok_encoder_num_layers": maetok_encoder_num_layers,
                "maetok_decoder_num_layers": maetok_decoder_num_layers,
                "maetok_aux_decoder_num_layers": maetok_aux_decoder_num_layers,
                "maetok_num_heads": maetok_num_heads,
                "maetok_mlp_ratio": maetok_mlp_ratio,
                "maetok_dropout": maetok_dropout,
                "maetok_max_num_decoder_tokens": maetok_max_num_decoder_tokens,
                "maetok_enable_masking": maetok_enable_masking,
                "maetok_mask_ratio": maetok_mask_ratio,
                "maetok_mask_ratio_y": maetok_mask_ratio_y,
                "maetok_reconstruction_loss_lambda": maetok_reconstruction_loss_lambda,
                "maetok_action_loss_lambda": maetok_action_loss_lambda,
                "maetok_action_token_dim": maetok_action_token_dim,
                "use_action_input_in_maetok": use_action_input_in_maetok,
                "only_use_action_input_in_maetok": only_use_action_input_in_maetok,
                "reasoning_loss_lambda": reasoning_loss_lambda,
                # FAST tokenizer
                "fast_tokenizer_path": fast_tokenizer_path,
                "fast_action_vocab_size": fast_action_vocab_size,
                # Two-stage training
                "training_stage": training_stage,
                "freeze_maetok_stage2": freeze_maetok_stage2,
                "maetok_input_time": maetok_input_time,
                "flare_input_time": flare_input_time,
            }

            if "nvidia/GR00T-N1.5-3B" in pretrained_model_name_or_path:
                key_mapping = {
                    "action_head.future_tokens.weight": "action_head.future_tokens.weight_l",
                }

        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, \
                action_head_update=update_action_head_cfg, key_mapping=key_mapping, **kwargs
        )
        
        
        # Handle action head initialization based on load_action_head flag
        if not load_action_head:
            # Initialize action head from scratch
            print("Initializing action head from scratch. Only loading backbone.")
            action_head_cfg = FlowmatchingActionHeadConfig(**pretrained_model.config.action_head_cfg)
            action_head_cfg.num_target_vision_tokens = vision_token_num
            action_head_cfg.flare_loss_lambda = flare_loss_lambda
            action_head_cfg.flare_align_layers = flare_align_layers
            action_head_cfg.image_count = image_count
            action_head_cfg.video_only = video_only
            # MAETok configs
            action_head_cfg.use_maetok = use_maetok
            action_head_cfg.maetok_latent_dim = maetok_latent_dim
            action_head_cfg.maetok_num_latent_tokens = maetok_num_latent_tokens
            action_head_cfg.maetok_encoder_num_layers = maetok_encoder_num_layers
            action_head_cfg.maetok_decoder_num_layers = maetok_decoder_num_layers
            action_head_cfg.maetok_aux_decoder_num_layers = maetok_aux_decoder_num_layers
            action_head_cfg.maetok_num_heads = maetok_num_heads
            action_head_cfg.maetok_mlp_ratio = maetok_mlp_ratio
            action_head_cfg.maetok_dropout = maetok_dropout
            action_head_cfg.maetok_max_num_decoder_tokens = maetok_max_num_decoder_tokens
            action_head_cfg.maetok_enable_masking = maetok_enable_masking
            action_head_cfg.maetok_mask_ratio = maetok_mask_ratio
            action_head_cfg.maetok_mask_ratio_y = maetok_mask_ratio_y
            action_head_cfg.maetok_reconstruction_loss_lambda = maetok_reconstruction_loss_lambda
            action_head_cfg.maetok_action_loss_lambda = maetok_action_loss_lambda
            action_head_cfg.maetok_action_token_dim = maetok_action_token_dim
            action_head_cfg.use_action_input_in_maetok = use_action_input_in_maetok
            action_head_cfg.only_use_action_input_in_maetok = only_use_action_input_in_maetok
            action_head_cfg.reasoning_loss_lambda = reasoning_loss_lambda
            # FAST tokenizer
            action_head_cfg.fast_tokenizer_path = fast_tokenizer_path
            action_head_cfg.fast_action_vocab_size = fast_action_vocab_size
            # Two-stage training
            action_head_cfg.training_stage = training_stage
            action_head_cfg.freeze_maetok_stage2 = freeze_maetok_stage2
            action_head_cfg.maetok_input_time = maetok_input_time
            action_head_cfg.flare_input_time = flare_input_time

            pretrained_model.action_head = FlowmatchingActionHead(action_head_cfg)
            
            # ============================================================================ #
            # METHOD 2: Load MAETok weights separately (without resume)
            # - For Stage2, if maetok_checkpoint_path is provided, load MAETok weights
            # - This preserves ONLY MAETok weights from Stage1 checkpoint
            # - All other training states (optimizer, scheduler, step) start fresh
            # ============================================================================ #
            if training_stage == "stage2" and maetok_checkpoint_path is not None and use_maetok:
                print(f"Stage2: Loading MAETok weights from {maetok_checkpoint_path}")
                import torch
                import os
                import json
                from safetensors.torch import load_file
                
                # ============================================================================ #
                # Find and load checkpoint files (handle sharded safetensors)
                # ============================================================================ #
                maetok_state_dict = {}
                
                if os.path.isdir(maetok_checkpoint_path):
                    # Check for sharded safetensors (model-00001-of-00002.safetensors, etc.)
                    index_file = os.path.join(maetok_checkpoint_path, "model.safetensors.index.json")
                    
                    if os.path.exists(index_file):
                        # Sharded checkpoint: use index to find MAETok weights
                        print(f"Loading from sharded safetensors using index: {index_file}")
                        
                        with open(index_file, 'r') as f:
                            index = json.load(f)
                        
                        weight_map = index.get("weight_map", {})
                        
                        # Group MAETok keys by their shard file
                        maetok_files = {}
                        for key in weight_map.keys():
                            if "maetok." in key:
                                shard_file = weight_map[key]
                                if shard_file not in maetok_files:
                                    maetok_files[shard_file] = []
                                maetok_files[shard_file].append(key)
                        
                        print(f"Found MAETok weights in {len(maetok_files)} shard(s)")
                        
                        # Load MAETok weights from each shard
                        for shard_file, keys in maetok_files.items():
                            shard_path = os.path.join(maetok_checkpoint_path, shard_file)
                            print(f"  Loading {len(keys)} MAETok keys from {shard_file}")
                            
                            shard_state = load_file(shard_path)
                            
                            for key in keys:
                                # Normalize key: remove prefixes to get "maetok.*" format
                                if key.startswith("module.action_head.maetok."):
                                    new_key = key.replace("module.action_head.", "")
                                elif key.startswith("action_head.maetok."):
                                    new_key = key.replace("action_head.", "")
                                elif key.startswith("maetok."):
                                    new_key = key
                                else:
                                    continue
                                
                                maetok_state_dict[new_key] = shard_state[key]
                    
                    else:
                        # Single safetensors file
                        safetensor_path = os.path.join(maetok_checkpoint_path, "model.safetensors")
                        bin_path = os.path.join(maetok_checkpoint_path, "pytorch_model.bin")
                        
                        if os.path.exists(safetensor_path):
                            print(f"Loading from single safetensors: {safetensor_path}")
                            stage1_checkpoint = load_file(safetensor_path)
                        elif os.path.exists(bin_path):
                            print(f"Loading from pytorch_model.bin: {bin_path}")
                            stage1_checkpoint = torch.load(bin_path, map_location="cpu")
                        else:
                            raise FileNotFoundError(
                                f"No checkpoint file found in {maetok_checkpoint_path}"
                            )
                        
                        # Filter MAETok keys
                        for key, value in stage1_checkpoint.items():
                            if "maetok." in key:
                                if key.startswith("module.action_head.maetok."):
                                    new_key = key.replace("module.action_head.", "")
                                elif key.startswith("action_head.maetok."):
                                    new_key = key.replace("action_head.", "")
                                elif key.startswith("maetok."):
                                    new_key = key
                                else:
                                    continue
                                maetok_state_dict[new_key] = value
                else:
                    # Direct file path
                    if maetok_checkpoint_path.endswith(".safetensors"):
                        stage1_checkpoint = load_file(maetok_checkpoint_path)
                    else:
                        stage1_checkpoint = torch.load(maetok_checkpoint_path, map_location="cpu")
                    
                    # Extract from wrapped checkpoint format
                    if "model_state_dict" in stage1_checkpoint:
                        model_state = stage1_checkpoint["model_state_dict"]
                    elif "state_dict" in stage1_checkpoint:
                        model_state = stage1_checkpoint["state_dict"]
                    else:
                        model_state = stage1_checkpoint
                    
                    # Filter MAETok keys
                    for key, value in model_state.items():
                        if "maetok." in key:
                            if key.startswith("module.action_head.maetok."):
                                new_key = key.replace("module.action_head.", "")
                            elif key.startswith("action_head.maetok."):
                                new_key = key.replace("action_head.", "")
                            elif key.startswith("maetok."):
                                new_key = key
                            else:
                                continue
                            maetok_state_dict[new_key] = value
                
                # ============================================================================ #
                # Load MAETok weights into model
                # ============================================================================ #
                print(f"Found {len(maetok_state_dict)} MAETok parameters in Stage1 checkpoint")
                
                if len(maetok_state_dict) == 0:
                    print("⚠️  WARNING: No MAETok parameters found in checkpoint!")
                    print("Available keys sample:")
                    if os.path.isdir(maetok_checkpoint_path):
                        index_file = os.path.join(maetok_checkpoint_path, "model.safetensors.index.json")
                        if os.path.exists(index_file):
                            with open(index_file, 'r') as f:
                                index = json.load(f)
                            sample_keys = list(index.get("weight_map", {}).keys())[:10]
                            for k in sample_keys:
                                print(f"  {k}")
                else:
                    # Load MAETok weights (strict=False to allow missing keys for other modules)
                    missing_keys, unexpected_keys = pretrained_model.action_head.load_state_dict(
                        maetok_state_dict, strict=False
                    )
                    
                    # Filter keys for reporting
                    missing_maetok = [k for k in missing_keys if "maetok." in k]
                    unexpected_maetok = [k for k in unexpected_keys if "maetok." in k]
                    
                    print(f"MAETok loading results:")
                    print(f"  ✓ Loaded {len(maetok_state_dict)} parameters")
                    
                    if len(missing_maetok) > 0:
                        print(f"  ⚠ Missing MAETok keys: {len(missing_maetok)}")
                        print(f"     {missing_maetok[:5]}")  # Show first 5
                    
                    if len(unexpected_maetok) > 0:
                        print(f"  ⚠ Unexpected MAETok keys: {len(unexpected_maetok)}")
                        print(f"     {unexpected_maetok[:5]}")
                    
                    # Verify successful loading
                    if len(missing_maetok) == 0:
                        print("  ✅ MAETok weights successfully loaded!")
                    else:
                        print("  ⚠️ Warning: Some MAETok weights are missing!")
        
        elif not resume and "nvidia/GR00T-N1.5-3B" in pretrained_model_name_or_path:
            for name, param in pretrained_model.action_head.named_parameters():
                # print(name, type(name), end=" / ")
                if "flare" in name or "future_tokens" in name:
                    pretrained_model.action_head._init_weights(param, name)
                    print(f"Reinitialized {name}, {type(param)}")

        pretrained_model.backbone.set_trainable_parameters(
            tune_visual=tune_visual, tune_llm=tune_llm
        )
        
        # Set trainable parameters based on training stage
        if training_stage == "stage1":
            # ============================================================================ #
            # STAGE 1: Train MAETok only
            # - MAETok is trainable (reconstruction + discrete action loss)
            # - DiT and projectors are frozen
            # - vlln and vl_self_attention are frozen (not used in stage1 loss)
            # ============================================================================ #
            print("Stage 1: Training MAETok only")
            pretrained_model.action_head.set_trainable_parameters(
                tune_projector=False, tune_diffusion_model=False
            )
            # MAETok and its projector should be trainable
            if hasattr(pretrained_model.action_head, 'maetok'):
                for param in pretrained_model.action_head.maetok.parameters():
                    param.requires_grad = True
            # Freeze vlln and vl_self_attention (unused in stage1)
            for param in pretrained_model.action_head.vlln.parameters():
                param.requires_grad = False
            for param in pretrained_model.action_head.vl_self_attention.parameters():
                param.requires_grad = False

            pretrained_model.action_head.freeze_unused_output_streams()

        elif training_stage == "stage2":
            # ============================================================================ #
            # STAGE 2: Train DiT (optionally freeze/fine-tune MAETok)
            # - DiT is trainable
            # - Projectors are trainable
            # - MAETok: frozen if freeze_maetok_stage2=True, trainable otherwise
            # ============================================================================ #
            if freeze_maetok_stage2:
                print("Stage 2: Training DiT with frozen MAETok")
            else:
                print("Stage 2: Training DiT with fine-tuned MAETok")
            
            pretrained_model.action_head.set_trainable_parameters(
                tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )

            pretrained_model.action_head.freeze_unused_output_streams()

            # Handle MAETok freezing based on config
            if freeze_maetok_stage2:
                pretrained_model.action_head.freeze_maetok_parameters()
            else:
                pretrained_model.action_head.unfreeze_maetok_parameters()
            
        else:
            # Default behavior
            pretrained_model.action_head.set_trainable_parameters(
                tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )
        
        return pretrained_model

    @classmethod
    def from_same_trained(cls, pretrained_model_name_or_path: str, load_action_head: bool=True, **kwargs):
        tune_visual = kwargs.pop("tune_visual", True)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)

        print(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")
        print(f"Tune backbone vision tower: {tune_visual}")
        print(f"Tune backbone LLM: {tune_llm}")
        print(f"Tune action head projector: {tune_projector}")
        print(f"Tune action head DiT: {tune_diffusion_model}")

        # get the current model path being downloaded
        try:
            # NOTE(YL) This downloads the model to the local cache and returns the local path to the model
            # saved in ~/.cache/huggingface/hub/
            local_model_path = snapshot_download(pretrained_model_name_or_path, repo_type="model")
            # HFValidationError, RepositoryNotFoundError
        except (HFValidationError, RepositoryNotFoundError):
            print(
                f"Model not found or avail in the huggingface hub. Loading from local path: {pretrained_model_name_or_path}"
            )
            local_model_path = pretrained_model_name_or_path

        vision_token_num = kwargs.pop("vision_token_num", 64)
        flare_loss_lambda = kwargs.pop("flare_loss_lambda", 0)
        flare_align_layers = kwargs.pop("flare_align_layers", 12)
        image_count = kwargs.pop("image_count", 1)
        resume = kwargs.pop("resume", False)
        video_only = kwargs.pop("video_only", False)
        # MAETok related parameters
        use_maetok = kwargs.pop("use_maetok", True)
        maetok_latent_dim = kwargs.pop("maetok_latent_dim", 2048)
        maetok_num_latent_tokens = kwargs.pop("maetok_num_latent_tokens", 64)
        maetok_encoder_num_layers = kwargs.pop("maetok_encoder_num_layers", 8)
        maetok_decoder_num_layers = kwargs.pop("maetok_decoder_num_layers", 8)
        maetok_aux_decoder_num_layers = kwargs.pop("maetok_aux_decoder_num_layers", 4)
        maetok_num_heads = kwargs.pop("maetok_num_heads", 8)
        maetok_mlp_ratio = kwargs.pop("maetok_mlp_ratio", 4.0)
        maetok_dropout = kwargs.pop("maetok_dropout", 0.0)
        maetok_max_num_decoder_tokens = kwargs.pop("maetok_max_num_decoder_tokens", 1000)
        maetok_enable_masking = kwargs.pop("maetok_enable_masking", True)
        maetok_mask_ratio = kwargs.pop("maetok_mask_ratio", (0.4, 0.6))
        maetok_mask_ratio_y = kwargs.pop("maetok_mask_ratio_y", None)
        maetok_reconstruction_loss_lambda = kwargs.pop("maetok_reconstruction_loss_lambda", 1.0)
        maetok_action_loss_lambda = kwargs.pop("maetok_action_loss_lambda", 1.0)
        maetok_action_token_dim = kwargs.pop("maetok_action_token_dim", 512)
        use_action_input_in_maetok = kwargs.pop("use_action_input_in_maetok", False)
        only_use_action_input_in_maetok = kwargs.pop("only_use_action_input_in_maetok", False)
        reasoning_loss_lambda = kwargs.pop("reasoning_loss_lambda", 0.2)
        fast_tokenizer_path = kwargs.pop("fast_tokenizer_path", "physical-intelligence/fast")
        fast_action_vocab_size = kwargs.pop("fast_action_vocab_size", 2048)
        
        # Two-stage training parameters
        training_stage = kwargs.pop("training_stage", "stage2")
        freeze_maetok_stage2 = kwargs.pop("freeze_maetok_stage2", False)
        maetok_checkpoint_path = kwargs.pop("maetok_checkpoint_path", None)
        
        # Time configuration for inputs
        maetok_input_time = kwargs.pop("maetok_input_time", "current")
        flare_input_time = kwargs.pop("flare_input_time", "future")

        print("vision_token_num: ", vision_token_num)
        print("flare_loss_lambda: ", flare_loss_lambda)
        print("flare_align_layers: ", flare_align_layers)
        print("image_count: ", image_count)
        print("use_maetok: ", use_maetok)
        print("maetok_latent_dim: ", maetok_latent_dim)
        print("maetok_num_latent_tokens: ", maetok_num_latent_tokens)
        print("training_stage: ", training_stage)
        print("freeze_maetok_stage2: ", freeze_maetok_stage2)
        print("maetok_checkpoint_path: ", maetok_checkpoint_path)
        
        update_action_head_cfg = {
                "num_target_vision_tokens": vision_token_num,
                "flare_loss_lambda": flare_loss_lambda,
                "flare_align_layers": flare_align_layers,
                "image_count": image_count,
                # MAETok configs
                "use_maetok": use_maetok,
                "maetok_latent_dim": maetok_latent_dim,
                "maetok_num_latent_tokens": maetok_num_latent_tokens,
                "maetok_encoder_num_layers": maetok_encoder_num_layers,
                "maetok_decoder_num_layers": maetok_decoder_num_layers,
                "maetok_aux_decoder_num_layers": maetok_aux_decoder_num_layers,
                "maetok_num_heads": maetok_num_heads,
                "maetok_mlp_ratio": maetok_mlp_ratio,
                "maetok_dropout": maetok_dropout,
                "maetok_max_num_decoder_tokens": maetok_max_num_decoder_tokens,
                "maetok_enable_masking": maetok_enable_masking,
                "maetok_mask_ratio": maetok_mask_ratio,
                "maetok_mask_ratio_y": maetok_mask_ratio_y,
                "maetok_reconstruction_loss_lambda": maetok_reconstruction_loss_lambda,
                "maetok_action_loss_lambda": maetok_action_loss_lambda,
                "maetok_action_token_dim": maetok_action_token_dim,
                "use_action_input_in_maetok": use_action_input_in_maetok,
                "only_use_action_input_in_maetok": only_use_action_input_in_maetok,
                "reasoning_loss_lambda": reasoning_loss_lambda,
                "fast_tokenizer_path": fast_tokenizer_path,
                "fast_action_vocab_size": fast_action_vocab_size,
                # Two-stage training
                "training_stage": training_stage,
                "freeze_maetok_stage2": freeze_maetok_stage2,
                "maetok_checkpoint_path": maetok_checkpoint_path,
                # Time configuration for inputs
                "maetok_input_time": maetok_input_time,
                "flare_input_time": flare_input_time,
            }
        
        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True,action_head_update=update_action_head_cfg, **kwargs
        )

        print("Loading Info:")
        print(loading_info)
        
        
        pretrained_model.backbone.set_trainable_parameters(
            tune_visual=tune_visual, tune_llm=tune_llm
        )
        pretrained_model.action_head.set_trainable_parameters(
                tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )
        
        return pretrained_model


# register
AutoConfig.register("gr00t_n1_5", GR00T_N1_5_Config)
AutoModel.register(GR00T_N1_5_Config, GR00T_N1_5)
