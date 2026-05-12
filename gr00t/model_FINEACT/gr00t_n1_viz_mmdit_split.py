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

import numpy as np
import torch
import torch.nn as nn
import tree
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

import time

from .action_head.action_head_viz_decouple_mmdit_split import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from .backbone import EagleBackbone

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
        backbone_outputs_2 = self.backbone(backbone_inputs_2)
        action_head_outputs = self.action_head(backbone_outputs, action_inputs, backbone_outputs_2)

        self.validate_data(action_head_outputs, backbone_outputs, is_training=True)
        return action_head_outputs
    
    def forward_infer(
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
        backbone_outputs_2 = self.backbone(backbone_inputs_2)
        # action_head_outputs = self.action_head(backbone_outputs, action_inputs, backbone_outputs_2)

        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model_pred = self.action_head.get_action(backbone_outputs, action_inputs)

        # get_actions = model_pred        

        # self.validate_data(action_head_outputs, backbone_outputs, is_training=True)
        return model_pred, backbone_outputs_2.raw_vit_embeds

    def get_action(
        self,
        inputs: dict,
        verify_future_embedding: bool = False,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        # Because the behavior of backbones remains the same for training and inference, we can use `forward` for backbones.
        backbone_outputs = self.backbone(backbone_inputs)
        action_head_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_head_outputs, backbone_outputs, is_training=False)

        if verify_future_embedding:
            return action_head_outputs, backbone_outputs.raw_vit_embeds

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
        return action_head_outputs, end_time - start_time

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
        tune_visual = kwargs.pop("tune_visual", False)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)

        print(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")
        print(f"Tune backbone vision tower: {tune_visual}")
        print(f"Tune backbone LLM: {tune_llm}")
        print(f"Tune action head projector: {tune_projector}")
        print(f"Tune action head DiT: {tune_diffusion_model}")

        vision_token_num = kwargs.pop("vision_token_num", 32)
        flare_loss_lambda = kwargs.pop("flare_loss_lambda", 1.0)
        flare_align_layers = kwargs.pop("flare_align_layers", 12)
        image_count = kwargs.pop("image_count", 1)
        resume = kwargs.pop("resume", False)
        mmdit_layers = kwargs.pop("mmdit_layers", 12)
        checkpoint_finetune = kwargs.pop("checkpoint_finetune", False)
        image_logit_normal = kwargs.pop("image_logit_normal", False)
        video_only = kwargs.pop("video_only", False)

        print(f"New Loading model from {pretrained_model_name_or_path}")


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

        # key_mapping = {}

        # if load_action_head and checkpoint_finetune:

        #     for i in range(mmdit_layers):
        #         attn_keys = ["attn1.to_k.bias", "attn1.to_k.weight", "attn1.to_out.0.bias", "attn1.to_out.0.weight", \
        #                     "attn1.to_q.bias", "attn1.to_q.weight", "attn1.to_v.bias", "attn1.to_v.weight" ]
        #         for attn_key in attn_keys:
        #             key_mapping[f"action_head.model.transformer_blocks.{i}.{attn_key}"] = f"action_head.model.mmdit_blocks.{i}.{attn_key}"
        #         ff_keys = ["net.0.proj.bias", "net.0.proj.weight", "net.2.bias", "net.2.weight"]
        #         for ff_key in ff_keys:
        #             key_mapping[f"action_head.model.transformer_blocks.{i}.ff.{ff_key}"] = f"action_head.model.mmdit_blocks.{i}.ff_action.{ff_key}"
        #         norm_keys = ["linear.bias", "linear.weight"]
        #         for norm_key in norm_keys:
        #             key_mapping[f"action_head.model.transformer_blocks.{i}.norm1.{norm_key}"] = f"action_head.model.mmdit_blocks.{i}.norm1_action.{norm_key}"

        #     for i in range(mmdit_layers, 16):
        #         attn_keys = ["attn1.to_k.bias", "attn1.to_k.weight", "attn1.to_out.0.bias", "attn1.to_out.0.weight", \
        #                     "attn1.to_q.bias", "attn1.to_q.weight", "attn1.to_v.bias", "attn1.to_v.weight" ]
        #         for attn_key in attn_keys:
        #             key_mapping[f"action_head.model.transformer_blocks.{i}.{attn_key}"] = f"action_head.model.action_dit_blocks.{i-mmdit_layers}.{attn_key}"
        #         ff_keys = ["net.0.proj.bias", "net.0.proj.weight", "net.2.bias", "net.2.weight"]
        #         for ff_key in ff_keys:
        #             key_mapping[f"action_head.model.transformer_blocks.{i}.ff.{ff_key}"] = f"action_head.model.action_dit_blocks.{i-mmdit_layers}.ff.{ff_key}"
        #         norm_keys = ["linear.bias", "linear.weight"]
        #         for norm_key in norm_keys:
        #             key_mapping[f"action_head.model.transformer_blocks.{i}.norm1.{norm_key}"] = f"action_head.model.action_dit_blocks.{i-mmdit_layers}.norm1.{norm_key}"

        #     key_mapping["action_head.model.proj_out_1.bias"] = "action_head.model.proj_out_1_action.bias"
        #     key_mapping["action_head.model.proj_out_1.weight"] = "action_head.model.proj_out_1_action.weight"
        #     key_mapping["action_head.model.proj_out_2.bias"] = "action_head.model.proj_out_2_action.bias"
        #     key_mapping["action_head.model.proj_out_2.weight"] = "action_head.model.proj_out_2_action.weight"

        # update_action_head_cfg = {}

        # if load_action_head and checkpoint_finetune:
        #     update_action_head_cfg = {
        #         "num_target_vision_tokens": vision_token_num,
        #         "flare_loss_lambda": flare_loss_lambda,
        #         "flare_align_layers": flare_align_layers,
        #         "image_logit_normal": image_logit_normal,
        #         "diffusion_model_cfg": {
        #             "mmdit_layers": mmdit_layers
        #         }
        #     }

        # if not resume:
        #     local_files_only = False
        # else:
        #     local_files_only = True

        # pretrained_model, loading_info = super().from_pretrained(
        #     local_model_path, local_model_path=local_model_path, output_loading_info=True, local_files_only=local_files_only, \
        #         key_mapping=key_mapping, action_head_update=update_action_head_cfg, **kwargs
        # )

        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, **kwargs
        )

        if not load_action_head:
            print("TY: Initializing action head from scratch. Only loading backbone.")
            action_head_cfg = FlowmatchingActionHeadConfig(**pretrained_model.config.action_head_cfg)
            action_head_cfg.num_target_vision_tokens = vision_token_num
            action_head_cfg.flare_loss_lambda = flare_loss_lambda
            action_head_cfg.flare_align_layers = flare_align_layers
            action_head_cfg.image_count = image_count
            action_head_cfg.image_logit_normal = image_logit_normal
            action_head_cfg.diffusion_model_cfg["mmdit_layers"] = mmdit_layers
            action_head_cfg.video_only = video_only

            pretrained_model.action_head = FlowmatchingActionHead(action_head_cfg)

        # elif checkpoint_finetune:
        #     for name, param in pretrained_model.action_head.named_parameters():
        #         # print(name, type(name), end=" / ")
        #         if "image" in name or "vision" in name:
        #             pretrained_model.action_head._init_weights(param, name)
        #             print(f"Reinitialized {name}, {type(param)}")

        # if load_action_head and checkpoint_finetune:

        #     key_mapping = {}

        #     for i in range(mmdit_layers):
        #         ff_keys = ["net.0.proj.bias", "net.0.proj.weight", "net.2.bias", "net.2.weight"]
        #         for ff_key in ff_keys:
        #             key_mapping[f"action_head.model.mmdit_blocks.{i}.ff_action.{ff_key}"] = f"action_head.model.mmdit_blocks.{i}.ff_vision.{ff_key}"
        #         norm_keys = ["linear.bias", "linear.weight"]
        #         for norm_key in norm_keys:
        #             key_mapping[f"action_head.model.mmdit_blocks.{i}.norm1_action.{norm_key}"] = f"action_head.model.mmdit_blocks.{i}.norm1_vision.{norm_key}"

        #     for i in range(mmdit_layers, 16):
        #         attn_keys = ["attn1.to_k.bias", "attn1.to_k.weight", "attn1.to_out.0.bias", "attn1.to_out.0.weight", \
        #                     "attn1.to_q.bias", "attn1.to_q.weight", "attn1.to_v.bias", "attn1.to_v.weight" ]
        #         for attn_key in attn_keys:
        #             key_mapping[f"action_head.model.action_dit_blocks.{i-mmdit_layers}.{attn_key}"] = f"action_head.model.image_dit_blocks.{i-mmdit_layers}.{attn_key}"
        #         ff_keys = ["net.0.proj.bias", "net.0.proj.weight", "net.2.bias", "net.2.weight"]
        #         for ff_key in ff_keys:
        #             key_mapping[f"action_head.model.action_dit_blocks.{i-mmdit_layers}.ff.{ff_key}"] = f"action_head.model.image_dit_blocks.{i-mmdit_layers}.ff.{ff_key}"
        #         norm_keys = ["linear.bias", "linear.weight"]
        #         for norm_key in norm_keys:
        #             key_mapping[f"action_head.model.action_dit_blocks.{i-mmdit_layers}.norm1.{norm_key}"] = f"action_head.model.image_dit_blocks.{i-mmdit_layers}.norm1.{norm_key}"

        #     key_mapping["action_head.model.proj_out_1_action.bias"] = "action_head.model.proj_out_1_vision.bias"
        #     key_mapping["action_head.model.proj_out_1_action.weight"] = "action_head.model.proj_out_1_vision.weight"
        #     key_mapping["action_head.model.proj_out_2_action.bias"] = "action_head.model.proj_out_2_vision.bias"
        #     key_mapping["action_head.model.proj_out_2_action.weight"] = "action_head.model.proj_out_2_vision.weight"

        #     for src_name, dst_name in key_mapping.items():
        #         with torch.no_grad():
        #             dst = dict(pretrained_model.named_parameters())[dst_name]
        #             src = dict(pretrained_model.named_parameters())[src_name]
        #             dst.copy_(src.detach().to(dst.dtype).to(dst.device))

        #             print(f"Copied {src_name} to {dst_name}")

        pretrained_model.backbone.set_trainable_parameters(
            tune_visual=tune_visual, tune_llm=tune_llm
        )
        pretrained_model.action_head.set_trainable_parameters(
            tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
        )

        return pretrained_model
    

    @classmethod
    def from_same_trained(cls, pretrained_model_name_or_path: str, load_action_head: bool=True, **kwargs):
        tune_visual = kwargs.pop("tune_visual", False)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)

        print(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")
        print(f"Tune backbone vision tower: {tune_visual}")
        print(f"Tune backbone LLM: {tune_llm}")
        print(f"Tune action head projector: {tune_projector}")
        print(f"Tune action head DiT: {tune_diffusion_model}")

        vision_token_num = kwargs.pop("vision_token_num", 32)
        flare_loss_lambda = kwargs.pop("flare_loss_lambda", 1.0)
        flare_align_layers = kwargs.pop("flare_align_layers", 12)
        image_count = kwargs.pop("image_count", 1)
        image_logit_normal = kwargs.pop("image_logit_normal", False)

        mmdit_layers = kwargs.pop("mmdit_layers", 12)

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

        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, **kwargs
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
