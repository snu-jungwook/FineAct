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

import json
import os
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

from .action_head.flow_matching_action_head_flare_qformer_action_dit_discrete_ctf import (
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

        

        backbone_inputs, action_inputs = self.prepare_input(input_1)
        backbone_outputs = self.backbone(backbone_inputs)

        # Run a second backbone pass on input_2 (future step) when either
        # FLARE alignment uses future vision tokens (num_target_vision_tokens > 0)
        # or the QFormer is configured to read from the future step. The two
        # are independent: qformer_input_time="future" alone does NOT cause
        # action_head.future_tokens to be created or concatenated to DiT input.
        need_future_backbone = (
            self.action_head.config.num_target_vision_tokens > 0
            or getattr(self.action_head.config, "qformer_input_time", "current") == "future"
        )
        if need_future_backbone:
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

            backbone_inputs_2, action_inputs_2 = self.prepare_input(input_2)
            backbone_outputs_2 = self.backbone(backbone_inputs_2)
        else:
            backbone_outputs_2 = None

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
        dit_action_loss_lambda = kwargs.pop("dit_action_loss_lambda", 1.0)
        image_count = kwargs.pop("image_count", 1)
        resume = kwargs.pop("resume", False)
        video_only = kwargs.pop("video_only", False)

        # QFormer related parameters
        use_qformer = kwargs.pop("use_qformer", False)
        qformer_loss_lambda = kwargs.pop("qformer_loss_lambda", 0.2)
        num_qformer_queries = kwargs.pop("num_qformer_queries", 64)
        num_reasoning_tokens = kwargs.pop("num_reasoning_tokens", 64)
        qformer_align_layers = kwargs.pop("qformer_align_layers", 12)
        qformer_num_layers = kwargs.pop("qformer_num_layers", 4)
        qformer_num_heads = kwargs.pop("qformer_num_heads", 8)
        qformer_dropout = kwargs.pop("qformer_dropout", 0.0)
        qformer_mlp_ratio = kwargs.pop("qformer_mlp_ratio", 4.0)
        action_horizon = kwargs.pop("action_horizon", 16)
        action_dim = kwargs.pop("action_dim", 32)
        
        # Two-stage training parameters
        training_stage = kwargs.pop("training_stage", "stage2")
        stage1_load_qformer_weights = kwargs.pop("stage1_load_qformer_weights", False)
        qformer_checkpoint_path = kwargs.pop("qformer_checkpoint_path", None)
        freeze_qformer_stage2 = kwargs.pop("freeze_qformer_stage2", False)
        qformer_input_time = kwargs.pop("qformer_input_time", "current")

        # OpenVLA discrete action loss parameters
        openvla_discrete_action_loss_lambda = kwargs.pop("openvla_discrete_action_loss_lambda", 0.0)
        openvla_num_bins = kwargs.pop("openvla_num_bins", 256)
        openvla_discrete_head_hidden_ratio = kwargs.pop("openvla_discrete_head_hidden_ratio", 1.0)
        openvla_modality_json_path = kwargs.pop("openvla_modality_json_path", "/sjw_alinlab1/home/jungwook/robocasa_mg_gr00t_100/meta/modality.json")
        openvla_discrete_action_dim = kwargs.pop("openvla_discrete_action_dim", None)
        openvla_action_keys = kwargs.pop("openvla_action_keys", None)
        openvla_per_step_action_min = kwargs.pop("openvla_per_step_action_min", None)
        openvla_per_step_action_max = kwargs.pop("openvla_per_step_action_max", None)
        discrete_action_indices = kwargs.pop("discrete_action_indices", None)
        ctf_num_levels = kwargs.pop("ctf_num_levels", 3)
        ctf_num_bins = kwargs.pop("ctf_num_bins", 8)
        max_num_embodiments = kwargs.pop("max_num_embodiments", 32)
        debug_discrete_head_usage = kwargs.pop("debug_discrete_head_usage", False)
        zero_touch_unused_discrete_heads = kwargs.pop("zero_touch_unused_discrete_heads", False)
        merge_eef_discrete_heads = kwargs.pop("merge_eef_discrete_heads", False)
        # Mix-only: per-embodiment discrete heads (None = legacy single-head path).
        per_embodiment_discrete_specs = kwargs.pop("per_embodiment_discrete_specs", None)
        keep_pretrained_action_head_when_no_load = kwargs.pop("keep_pretrained_action_head_when_no_load", False)
        kwargs.pop("debug_pretrained_loading", False)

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
                "dit_action_loss_lambda": dit_action_loss_lambda,
                "image_count": image_count,
                # QFormer configs
                "use_qformer": use_qformer,
                "qformer_loss_lambda": qformer_loss_lambda,
                "num_reasoning_tokens": num_reasoning_tokens,
                "qformer_align_layers": qformer_align_layers,
                "qformer_num_layers": qformer_num_layers,
                "qformer_num_heads": qformer_num_heads,
                "qformer_dropout": qformer_dropout,
                "qformer_mlp_ratio": qformer_mlp_ratio,
                # Two-stage training
                "training_stage": training_stage,
                "freeze_qformer_stage2": freeze_qformer_stage2,
                "qformer_input_time": qformer_input_time,
                # OpenVLA discrete action loss
                "openvla_discrete_action_loss_lambda": openvla_discrete_action_loss_lambda,
                "openvla_num_bins": openvla_num_bins,
                "openvla_discrete_head_hidden_ratio": openvla_discrete_head_hidden_ratio,
                "openvla_modality_json_path": openvla_modality_json_path,
                "openvla_discrete_action_dim": openvla_discrete_action_dim,
                "openvla_action_keys": openvla_action_keys,
                "openvla_per_step_action_min": openvla_per_step_action_min,
                "openvla_per_step_action_max": openvla_per_step_action_max,
                "discrete_action_indices": discrete_action_indices,
                "ctf_num_levels": ctf_num_levels,
                "ctf_num_bins": ctf_num_bins,
                "per_embodiment_discrete_specs": per_embodiment_discrete_specs,
                "action_horizon": action_horizon,
                "action_dim": action_dim,
                "max_num_embodiments": max_num_embodiments,
                "debug_discrete_head_usage": debug_discrete_head_usage,
                "zero_touch_unused_discrete_heads": zero_touch_unused_discrete_heads,
                "merge_eef_discrete_heads": merge_eef_discrete_heads,
            }

            if "nvidia/GR00T-N1.5-3B" in pretrained_model_name_or_path:
                key_mapping = {
                    "action_head.future_tokens.weight": "action_head.future_tokens.weight_l",
                }
        elif (not load_action_head) and keep_pretrained_action_head_when_no_load:
            # Keep no-load-actionhead mode.
            # action_head will be reinitialized below with current code config,
            # then pretrained action_head.* parameters are copied manually.
            update_action_head_cfg = {}

        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, \
                action_head_update=update_action_head_cfg, key_mapping=key_mapping, **kwargs
        )

        def _copy_action_head_from_snapshot_index(model, snapshot_path: str, key_map: dict):
            index_path = os.path.join(snapshot_path, "model.safetensors.index.json")
            if not os.path.exists(index_path):
                print(f"[ACTION_HEAD_COPY] index file not found: {index_path}")
                return

            from safetensors.torch import load_file

            with open(index_path, "r") as f:
                index_data = json.load(f)
            weight_map = index_data.get("weight_map", {})

            # Support both directions in case key_map is passed as:
            # - model_key -> checkpoint_key, or
            # - checkpoint_key -> model_key.
            forward_map = dict(key_map or {})
            reverse_map = {v: k for k, v in forward_map.items()}

            source_action_keys = [k for k in weight_map.keys() if k.startswith("action_head.")]
            model_state = model.action_head.state_dict()

            loaded = 0
            missing_target = []
            shape_mismatch = []
            shard_missing = []
            tensor_missing = []

            shard_to_items = {}
            for src_key in source_action_keys:
                shard_file = weight_map.get(src_key)
                dst_key = forward_map.get(src_key, reverse_map.get(src_key, src_key))
                if dst_key.startswith("action_head."):
                    dst_key = dst_key[len("action_head."):]
                shard_to_items.setdefault(shard_file, []).append((src_key, dst_key))

            for shard_file, items in shard_to_items.items():
                shard_path = os.path.join(snapshot_path, shard_file) if shard_file is not None else None
                if shard_path is None or (not os.path.exists(shard_path)):
                    for src_key, dst_key in items:
                        shard_missing.append((src_key, dst_key, shard_file))
                    continue

                shard_state = load_file(shard_path)
                for src_key, dst_key in items:
                    if src_key not in shard_state:
                        tensor_missing.append((src_key, dst_key, shard_file))
                        continue
                    if dst_key not in model_state:
                        missing_target.append((src_key, dst_key))
                        continue

                    src_tensor = shard_state[src_key]
                    dst_tensor = model_state[dst_key]
                    if tuple(src_tensor.shape) != tuple(dst_tensor.shape):
                        shape_mismatch.append((src_key, dst_key, tuple(src_tensor.shape), tuple(dst_tensor.shape)))
                        continue

                    with torch.no_grad():
                        dst_tensor.copy_(src_tensor.to(device=dst_tensor.device, dtype=dst_tensor.dtype))
                    loaded += 1

            print("=" * 80)
            print("[ACTION_HEAD_COPY] Manual action_head parameter copy summary")
            print(f"  snapshot_path: {snapshot_path}")
            print(f"  source_action_keys: {len(source_action_keys)}")
            print(f"  copied: {loaded}")
            print(f"  target_missing: {len(missing_target)}")
            print(f"  shape_mismatch: {len(shape_mismatch)}")
            print(f"  shard_missing: {len(shard_missing)}")
            print(f"  tensor_missing_in_shard: {len(tensor_missing)}")

            if missing_target:
                print("  [FAIL] target_missing_keys:")
                for src_key, dst_key in missing_target:
                    print(f"    - src={src_key} -> dst={dst_key}")
            if shape_mismatch:
                print("  [FAIL] shape_mismatch_keys:")
                for src_key, dst_key, src_shape, dst_shape in shape_mismatch:
                    print(f"    - src={src_key} {src_shape} -> dst={dst_key} {dst_shape}")
            if shard_missing:
                print("  [FAIL] shard_missing_keys:")
                for src_key, dst_key, shard_file in shard_missing:
                    print(f"    - src={src_key} -> dst={dst_key}, shard={shard_file}")
            if tensor_missing:
                print("  [FAIL] tensor_missing_in_loaded_shard:")
                for src_key, dst_key, shard_file in tensor_missing:
                    print(f"    - src={src_key} -> dst={dst_key}, shard={shard_file}")
            print("=" * 80)

        # Handle action head initialization based on load_action_head flag
        if not load_action_head:
            if keep_pretrained_action_head_when_no_load:
                print("No-load-actionhead with manual checkpoint copy enabled.")
                print("Reinitializing action_head from current code config, then copying action_head.* params from snapshot.")

                action_head_cfg = FlowmatchingActionHeadConfig(**pretrained_model.config.action_head_cfg)
                action_head_cfg.num_target_vision_tokens = vision_token_num
                action_head_cfg.flare_loss_lambda = flare_loss_lambda
                action_head_cfg.flare_align_layers = flare_align_layers
                action_head_cfg.dit_action_loss_lambda = dit_action_loss_lambda
                action_head_cfg.image_count = image_count
                action_head_cfg.video_only = video_only
                # QFormer configs
                action_head_cfg.use_qformer = use_qformer
                action_head_cfg.action_horizon = action_horizon
                action_head_cfg.action_dim = action_dim
                action_head_cfg.qformer_loss_lambda = qformer_loss_lambda
                action_head_cfg.num_qformer_queries = num_qformer_queries
                action_head_cfg.num_reasoning_tokens = num_reasoning_tokens
                action_head_cfg.qformer_align_layers = qformer_align_layers
                action_head_cfg.qformer_num_layers = qformer_num_layers
                action_head_cfg.qformer_num_heads = qformer_num_heads
                action_head_cfg.qformer_dropout = qformer_dropout
                action_head_cfg.qformer_mlp_ratio = qformer_mlp_ratio
                action_head_cfg.training_stage = training_stage
                action_head_cfg.freeze_qformer_stage2 = freeze_qformer_stage2
                action_head_cfg.qformer_input_time = qformer_input_time
                # OpenVLA discrete action loss
                action_head_cfg.openvla_discrete_action_loss_lambda = openvla_discrete_action_loss_lambda
                action_head_cfg.openvla_num_bins = openvla_num_bins
                action_head_cfg.openvla_discrete_head_hidden_ratio = openvla_discrete_head_hidden_ratio
                action_head_cfg.openvla_modality_json_path = openvla_modality_json_path
                action_head_cfg.openvla_discrete_action_dim = openvla_discrete_action_dim
                action_head_cfg.openvla_action_keys = openvla_action_keys
                action_head_cfg.openvla_per_step_action_min = openvla_per_step_action_min
                action_head_cfg.openvla_per_step_action_max = openvla_per_step_action_max
                action_head_cfg.discrete_action_indices = discrete_action_indices if discrete_action_indices is not None else []
                action_head_cfg.ctf_num_levels = ctf_num_levels
                action_head_cfg.ctf_num_bins = ctf_num_bins
                action_head_cfg.per_embodiment_discrete_specs = per_embodiment_discrete_specs
                action_head_cfg.max_num_embodiments = max_num_embodiments
                action_head_cfg.debug_discrete_head_usage = debug_discrete_head_usage
                action_head_cfg.zero_touch_unused_discrete_heads = zero_touch_unused_discrete_heads
                action_head_cfg.merge_eef_discrete_heads = merge_eef_discrete_heads

                pretrained_model.action_head = FlowmatchingActionHead(action_head_cfg)
                _copy_action_head_from_snapshot_index(
                    pretrained_model,
                    local_model_path,
                    key_mapping,
                )
                pretrained_model.config.action_head_cfg = pretrained_model.action_head.config.to_dict()
            else:
                # Initialize action head from scratch
                print("Initializing action head from scratch. Only loading backbone.")
                action_head_cfg = FlowmatchingActionHeadConfig(**pretrained_model.config.action_head_cfg)
                action_head_cfg.num_target_vision_tokens = vision_token_num
                action_head_cfg.flare_loss_lambda = flare_loss_lambda
                action_head_cfg.flare_align_layers = flare_align_layers
                action_head_cfg.dit_action_loss_lambda = dit_action_loss_lambda
                action_head_cfg.image_count = image_count
                action_head_cfg.video_only = video_only
                # QFormer configs
                action_head_cfg.use_qformer = use_qformer
                action_head_cfg.action_horizon = action_horizon
                action_head_cfg.action_dim = action_dim
                action_head_cfg.qformer_loss_lambda = qformer_loss_lambda
                action_head_cfg.num_qformer_queries = num_qformer_queries
                action_head_cfg.num_reasoning_tokens = num_reasoning_tokens
                action_head_cfg.qformer_align_layers = qformer_align_layers
                action_head_cfg.qformer_num_layers = qformer_num_layers
                action_head_cfg.qformer_num_heads = qformer_num_heads
                action_head_cfg.qformer_dropout = qformer_dropout
                action_head_cfg.qformer_mlp_ratio = qformer_mlp_ratio
                action_head_cfg.training_stage = training_stage
                action_head_cfg.freeze_qformer_stage2 = freeze_qformer_stage2
                action_head_cfg.qformer_input_time = qformer_input_time
                # OpenVLA discrete action loss
                action_head_cfg.openvla_discrete_action_loss_lambda = openvla_discrete_action_loss_lambda
                action_head_cfg.openvla_num_bins = openvla_num_bins
                action_head_cfg.openvla_discrete_head_hidden_ratio = openvla_discrete_head_hidden_ratio
                action_head_cfg.openvla_modality_json_path = openvla_modality_json_path
                action_head_cfg.openvla_discrete_action_dim = openvla_discrete_action_dim
                action_head_cfg.openvla_action_keys = openvla_action_keys
                action_head_cfg.openvla_per_step_action_min = openvla_per_step_action_min
                action_head_cfg.openvla_per_step_action_max = openvla_per_step_action_max
                action_head_cfg.discrete_action_indices = discrete_action_indices if discrete_action_indices is not None else []
                action_head_cfg.ctf_num_levels = ctf_num_levels
                action_head_cfg.ctf_num_bins = ctf_num_bins
                action_head_cfg.per_embodiment_discrete_specs = per_embodiment_discrete_specs
                action_head_cfg.max_num_embodiments = max_num_embodiments
                action_head_cfg.debug_discrete_head_usage = debug_discrete_head_usage
                action_head_cfg.zero_touch_unused_discrete_heads = zero_touch_unused_discrete_heads
                action_head_cfg.merge_eef_discrete_heads = merge_eef_discrete_heads

                pretrained_model.action_head = FlowmatchingActionHead(action_head_cfg)
                pretrained_model.config.action_head_cfg = pretrained_model.action_head.config.to_dict()

            # ============================================================================ #
            # METHOD 2: Load QFormer weights separately (without resume)
            # - For Stage2, if qformer_checkpoint_path is provided, load QFormer weights
            # - This preserves ONLY QFormer weights from Stage1 checkpoint
            # - All other training states (optimizer, scheduler, step) start fresh
            # ============================================================================ #
            if (training_stage == "stage2" or stage1_load_qformer_weights) and qformer_checkpoint_path is not None and use_qformer:
                print(f"Stage2: Loading QFormer weights from {qformer_checkpoint_path}")
                from safetensors.torch import load_file
                
                # ============================================================================ #
                # Find and load checkpoint files (handle sharded safetensors)
                # ============================================================================ #
                qformer_state_dict = {}
                
                if os.path.isdir(qformer_checkpoint_path):
                    # Check for sharded safetensors (model-00001-of-00002.safetensors, etc.)
                    index_file = os.path.join(qformer_checkpoint_path, "model.safetensors.index.json")
                    
                    if os.path.exists(index_file):
                        # Sharded checkpoint: use index to find QFormer weights
                        print(f"Loading from sharded safetensors using index: {index_file}")
                        
                        with open(index_file, 'r') as f:
                            index = json.load(f)
                        
                        weight_map = index.get("weight_map", {})
                        
                        # Group QFormer keys by their shard file
                        qformer_files = {}
                        for key in weight_map.keys():
                            if "qformer." in key:
                                shard_file = weight_map[key]
                                if shard_file not in qformer_files:
                                    qformer_files[shard_file] = []
                                qformer_files[shard_file].append(key)
                        
                        print(f"Found QFormer weights in {len(qformer_files)} shard(s)")
                        
                        # Load QFormer weights from each shard
                        for shard_file, keys in qformer_files.items():
                            shard_path = os.path.join(qformer_checkpoint_path, shard_file)
                            print(f"  Loading {len(keys)} QFormer keys from {shard_file}")
                            
                            shard_state = load_file(shard_path)
                            
                            for key in keys:
                                # Normalize key: remove prefixes to get "qformer.*" format
                                if key.startswith("module.action_head.qformer."):
                                    new_key = key.replace("module.action_head.", "")
                                elif key.startswith("action_head.qformer."):
                                    new_key = key.replace("action_head.", "")
                                elif key.startswith("qformer."):
                                    new_key = key
                                else:
                                    continue
                                
                                qformer_state_dict[new_key] = shard_state[key]
                    
                    else:
                        # Single safetensors file
                        safetensor_path = os.path.join(qformer_checkpoint_path, "model.safetensors")
                        bin_path = os.path.join(qformer_checkpoint_path, "pytorch_model.bin")
                        
                        if os.path.exists(safetensor_path):
                            print(f"Loading from single safetensors: {safetensor_path}")
                            stage1_checkpoint = load_file(safetensor_path)
                        elif os.path.exists(bin_path):
                            print(f"Loading from pytorch_model.bin: {bin_path}")
                            stage1_checkpoint = torch.load(bin_path, map_location="cpu")
                        else:
                            raise FileNotFoundError(
                                f"No checkpoint file found in {qformer_checkpoint_path}"
                            )
                        
                        # Filter QFormer keys
                        for key, value in stage1_checkpoint.items():
                            if "qformer." in key:
                                if key.startswith("module.action_head.qformer."):
                                    new_key = key.replace("module.action_head.", "")
                                elif key.startswith("action_head.qformer."):
                                    new_key = key.replace("action_head.", "")
                                elif key.startswith("qformer."):
                                    new_key = key
                                else:
                                    continue
                                qformer_state_dict[new_key] = value
                else:
                    # Direct file path
                    if qformer_checkpoint_path.endswith(".safetensors"):
                        stage1_checkpoint = load_file(qformer_checkpoint_path)
                    else:
                        stage1_checkpoint = torch.load(qformer_checkpoint_path, map_location="cpu")
                    
                    # Extract from wrapped checkpoint format
                    if "model_state_dict" in stage1_checkpoint:
                        model_state = stage1_checkpoint["model_state_dict"]
                    elif "state_dict" in stage1_checkpoint:
                        model_state = stage1_checkpoint["state_dict"]
                    else:
                        model_state = stage1_checkpoint
                    
                    # Filter QFormer keys
                    for key, value in model_state.items():
                        if "qformer." in key:
                            if key.startswith("module.action_head.qformer."):
                                new_key = key.replace("module.action_head.", "")
                            elif key.startswith("action_head.qformer."):
                                new_key = key.replace("action_head.", "")
                            elif key.startswith("qformer."):
                                new_key = key
                            else:
                                continue
                            qformer_state_dict[new_key] = value
                
                # ============================================================================ #
                # Load QFormer weights into model
                # ============================================================================ #
                print(f"Found {len(qformer_state_dict)} QFormer parameters in Stage1 checkpoint")
                
                if len(qformer_state_dict) == 0:
                    print("⚠️  WARNING: No QFormer parameters found in checkpoint!")
                    print("Available keys sample:")
                    if os.path.isdir(qformer_checkpoint_path):
                        index_file = os.path.join(qformer_checkpoint_path, "model.safetensors.index.json")
                        if os.path.exists(index_file):
                            with open(index_file, 'r') as f:
                                index = json.load(f)
                            sample_keys = list(index.get("weight_map", {}).keys())[:10]
                            for k in sample_keys:
                                print(f"  {k}")
                else:
                    # Load QFormer weights (strict=False to allow missing keys for other modules)
                    missing_keys, unexpected_keys = pretrained_model.action_head.load_state_dict(
                        qformer_state_dict, strict=False
                    )
                    
                    # Filter keys for reporting
                    missing_qformer = [k for k in missing_keys if "qformer." in k]
                    unexpected_qformer = [k for k in unexpected_keys if "qformer." in k]
                    
                    print(f"QFormer loading results:")
                    print(f"  ✓ Loaded {len(qformer_state_dict)} parameters")
                    
                    if len(missing_qformer) > 0:
                        print(f"  ⚠ Missing QFormer keys: {len(missing_qformer)}")
                        print(f"     {missing_qformer[:5]}")  # Show first 5
                    
                    if len(unexpected_qformer) > 0:
                        print(f"  ⚠ Unexpected QFormer keys: {len(unexpected_qformer)}")
                        print(f"     {unexpected_qformer[:5]}")
                    
                    # Verify successful loading
                    if len(missing_qformer) == 0:
                        print("  ✅ QFormer weights successfully loaded!")
                    else:
                        print("  ⚠️ Warning: Some QFormer weights are missing!")
        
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
            # STAGE 1: Train QFormer + DiT together
            # - QFormer and DiT are both trainable
            # - Projectors (state/action encoder/decoder) are trainable
            # - vlln and vl_self_attention are frozen (not used in stage1 loss)
            # ============================================================================ #
            print("Stage 1: Training QFormer + DiT together")
            pretrained_model.action_head.set_trainable_parameters(
                tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )
            # Freeze vlln and vl_self_attention (unused in stage1)
            for param in pretrained_model.action_head.vlln.parameters():
                param.requires_grad = False
            for param in pretrained_model.action_head.vl_self_attention.parameters():
                param.requires_grad = False
            
        elif training_stage == "stage2":
            # ============================================================================ #
            # STAGE 2: Train DiT (optionally freeze/fine-tune QFormer)
            # - DiT is trainable
            # - Projectors are trainable
            # - QFormer: frozen if freeze_qformer_stage2=True, trainable otherwise
            # ============================================================================ #
            if freeze_qformer_stage2:
                print("Stage 2: Training DiT with frozen QFormer")
            else:
                print("Stage 2: Training DiT with fine-tuned QFormer")
            
            pretrained_model.action_head.set_trainable_parameters(
                tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )
            
            # Handle QFormer freezing based on config
            if freeze_qformer_stage2:
                pretrained_model.action_head.freeze_qformer_parameters()
            else:
                pretrained_model.action_head.unfreeze_qformer_parameters()
        else:
            # Default behavior
            pretrained_model.action_head.set_trainable_parameters(
                tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )
        pretrained_model.action_horizon = action_horizon
        pretrained_model.action_dim = action_dim
        pretrained_model.config.action_horizon = action_horizon
        pretrained_model.config.action_dim = action_dim
        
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
        dit_action_loss_lambda = kwargs.pop("dit_action_loss_lambda", 1.0)
        image_count = kwargs.pop("image_count", 1)
        resume = kwargs.pop("resume", False)
        video_only = kwargs.pop("video_only", False)
        # QFormer related parameters
        use_qformer = kwargs.pop("use_qformer", True)
        qformer_loss_lambda = kwargs.pop("qformer_loss_lambda", 0.2)
        num_qformer_queries = kwargs.pop("num_qformer_queries", 64)
        num_reasoning_tokens = kwargs.pop("num_reasoning_tokens", 64)
        qformer_align_layers = kwargs.pop("qformer_align_layers", 12)
        qformer_num_layers = kwargs.pop("qformer_num_layers", 4)
        qformer_num_heads = kwargs.pop("qformer_num_heads", 8)
        qformer_dropout = kwargs.pop("qformer_dropout", 0.0)
        qformer_mlp_ratio = kwargs.pop("qformer_mlp_ratio", 4.0)
        action_horizon = kwargs.pop("action_horizon", 16)
        action_dim = kwargs.pop("action_dim", 32)
        action_horizon = kwargs.pop("action_horizon", 16)
        action_dim = kwargs.pop("action_dim", 32)
        
        # Two-stage training parameters
        training_stage = kwargs.pop("training_stage", "stage2")
        freeze_qformer_stage2 = kwargs.pop("freeze_qformer_stage2", False)
        qformer_checkpoint_path = kwargs.pop("qformer_checkpoint_path", None)
        qformer_input_time = kwargs.pop("qformer_input_time", "current")


        # OpenVLA discrete action loss parameters (same as from_pretrained)
        openvla_discrete_action_loss_lambda = kwargs.pop("openvla_discrete_action_loss_lambda", 0.0)
        openvla_num_bins = kwargs.pop("openvla_num_bins", 256)
        openvla_discrete_head_hidden_ratio = kwargs.pop("openvla_discrete_head_hidden_ratio", 1.0)
        openvla_modality_json_path = kwargs.pop("openvla_modality_json_path", "/sjw_alinlab1/home/jungwook/robocasa_mg_gr00t_100/meta/modality.json")
        openvla_discrete_action_dim = kwargs.pop("openvla_discrete_action_dim", None)
        openvla_action_keys = kwargs.pop("openvla_action_keys", None)
        openvla_per_step_action_min = kwargs.pop("openvla_per_step_action_min", None)
        openvla_per_step_action_max = kwargs.pop("openvla_per_step_action_max", None)
        discrete_action_indices = kwargs.pop("discrete_action_indices", None)
        ctf_num_levels = kwargs.pop("ctf_num_levels", 3)
        ctf_num_bins = kwargs.pop("ctf_num_bins", 8)
        # Mix-only: per-embodiment discrete heads (None = legacy single-head path).
        per_embodiment_discrete_specs = kwargs.pop("per_embodiment_discrete_specs", None)

        update_action_head_cfg = {
                "num_target_vision_tokens": vision_token_num,
                "flare_loss_lambda": flare_loss_lambda,
                "flare_align_layers": flare_align_layers,
                "dit_action_loss_lambda": dit_action_loss_lambda,
                "image_count": image_count,
                # QFormer configs
                "use_qformer": use_qformer,
                "qformer_loss_lambda": qformer_loss_lambda,
                "num_qformer_queries": num_qformer_queries,
                "num_reasoning_tokens": num_reasoning_tokens,
                "qformer_align_layers": qformer_align_layers,
                "qformer_num_layers": qformer_num_layers,
                "qformer_num_heads": qformer_num_heads,
                "qformer_dropout": qformer_dropout,
                "qformer_mlp_ratio": qformer_mlp_ratio,
                # Two-stage training
                "training_stage": training_stage,
                "freeze_qformer_stage2": freeze_qformer_stage2,
                "qformer_checkpoint_path": qformer_checkpoint_path,
                "qformer_input_time": qformer_input_time,
                # OpenVLA discrete action loss
                "openvla_discrete_action_loss_lambda": openvla_discrete_action_loss_lambda,
                "openvla_num_bins": openvla_num_bins,
                "openvla_discrete_head_hidden_ratio": openvla_discrete_head_hidden_ratio,
                "openvla_modality_json_path": openvla_modality_json_path,
                "openvla_discrete_action_dim": openvla_discrete_action_dim,
                "openvla_action_keys": openvla_action_keys,
                "openvla_per_step_action_min": openvla_per_step_action_min,
                "openvla_per_step_action_max": openvla_per_step_action_max,
                "discrete_action_indices": discrete_action_indices,
                "ctf_num_levels": ctf_num_levels,
                "ctf_num_bins": ctf_num_bins,
                "per_embodiment_discrete_specs": per_embodiment_discrete_specs,
                "action_horizon": action_horizon,
                "action_dim": action_dim,
            }
        
        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True,action_head_update=update_action_head_cfg, **kwargs
        )

        print("Loading Info:")
        print(loading_info)
        print("vision_token_num:", vision_token_num, "num_reasoning_tokens:", num_reasoning_tokens, "num_qformer_queries:", num_qformer_queries)
        
        pretrained_model.backbone.set_trainable_parameters(
            tune_visual=tune_visual, tune_llm=tune_llm
        )
        pretrained_model.action_head.set_trainable_parameters(
                tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )
        pretrained_model.action_horizon = action_horizon
        pretrained_model.action_dim = action_dim
        pretrained_model.config.action_horizon = action_horizon
        pretrained_model.config.action_dim = action_dim
        
        return pretrained_model


# register
AutoConfig.register("gr00t_n1_5", GR00T_N1_5_Config)
AutoModel.register(GR00T_N1_5_Config, GR00T_N1_5)
