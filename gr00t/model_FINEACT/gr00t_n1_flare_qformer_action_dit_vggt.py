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
import torch.nn.functional as F
import tree
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

from .action_head.flow_matching_action_head_flare_qformer_action_dit_vggt import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from .backbone import EagleBackbone
#from .diff_sit import SiT

# VGGT imports
try:
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from PIL import Image
    from torchvision import transforms as TF
    VGGT_AVAILABLE = True
except ImportError:
    VGGT_AVAILABLE = False
    print("Warning: VGGT not available. Install with: pip install -e /path/to/vggt")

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
    
    # VGGT configuration
    use_vggt: bool = field(default=True, metadata={"help": "Whether to use VGGT for depth/point map extraction."})
    vggt_model_name: str = field(default="facebook/VGGT-1B", metadata={"help": "VGGT model name or path."})
    vggt_output_type: str = field(default="both", metadata={"help": "VGGT output type: 'depth', 'point', or 'both'."})
    
    # VGGT feature integration in Q-former
    use_vggt_depth_feature: bool = field(default=False, metadata={"help": "Whether to use VGGT depth features in Q-former."})
    use_vggt_world_points_feature: bool = field(default=False, metadata={"help": "Whether to use VGGT world points features in Q-former."})
    vggt_num_images: int = field(default=1, metadata={"help": "Number of images to use from VGGT features."})
    num_depth_tokens: int = field(default=32, metadata={"help": "Number of learnable tokens for depth features."})
    num_world_points_tokens: int = field(default=32, metadata={"help": "Number of learnable tokens for world points features."})
    vggt_feature_dim: int = field(default=1024, metadata={"help": "Dimension of VGGT features."})
    vggt_depth_loss_lambda: float = field(default=0.2, metadata={"help": "Lambda for VGGT depth loss."})
    vggt_world_points_loss_lambda: float = field(default=0.2, metadata={"help": "Lambda for VGGT world points loss."})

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
        
        # Initialize VGGT config (model will be loaded in from_pretrained)
        self.use_vggt = getattr(config, 'use_vggt', True)
        self.vggt_model = None
        self.vggt_model_name = getattr(config, 'vggt_model_name', 'facebook/VGGT-1B')

    def _preprocess_pil_images_for_vggt(self, pil_images: list) -> torch.Tensor:
        """
        Preprocess PIL Images for VGGT using the same logic as load_and_preprocess_images.
        This version directly processes PIL images without disk I/O.
        
        Args:
            pil_images: List of PIL.Image objects
        
        Returns:
            torch.Tensor of shape [S, 3, H, W] ready for VGGT
        """
        if not VGGT_AVAILABLE:
            raise ImportError("VGGT not available")
        
        if len(pil_images) == 0:
            raise ValueError("At least 1 image is required")
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        images = []
        shapes = set()
        to_tensor = TF.ToTensor()
        target_size = 518
        mode = "crop"  # Default mode used in load_and_preprocess_images
        
        # Process each PIL image (same logic as load_and_preprocess_images)
        for img in pil_images:
            # If there's an alpha channel, blend onto white background
            if img.mode == "RGBA":
                background = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(background, img)
            
            # Convert to RGB
            img = img.convert("RGB")
            
            width, height = img.size
            
            if mode == "pad":
                # Make the largest dimension 518px while maintaining aspect ratio
                if width >= height:
                    new_width = target_size
                    new_height = round(height * (new_width / width) / 14) * 14
                else:
                    new_height = target_size
                    new_width = round(width * (new_height / height) / 14) * 14
            else:  # mode == "crop"
                # Set width to 518px
                new_width = target_size
                # Calculate height maintaining aspect ratio, divisible by 14
                new_height = round(height * (new_width / width) / 14) * 14
            
            # Resize with new dimensions
            img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
            img = to_tensor(img)  # Convert to tensor (0, 1)
            
            # Center crop height if it's larger than 518 (only in crop mode)
            if mode == "crop" and new_height > target_size:
                start_y = (new_height - target_size) // 2
                img = img[:, start_y : start_y + target_size, :]
            
            # For pad mode, pad to make a square of target_size x target_size
            if mode == "pad":
                h_padding = target_size - img.shape[1]
                w_padding = target_size - img.shape[2]
                
                if h_padding > 0 or w_padding > 0:
                    pad_top = h_padding // 2
                    pad_bottom = h_padding - pad_top
                    pad_left = w_padding // 2
                    pad_right = w_padding - pad_left
                    
                    img = torch.nn.functional.pad(
                        img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                    )
            
            shapes.add((img.shape[1], img.shape[2]))
            images.append(img)
        
        # Handle different shapes (same logic as load_and_preprocess_images)
        if len(shapes) > 1:
            max_height = max(shape[0] for shape in shapes)
            max_width = max(shape[1] for shape in shapes)
            
            padded_images = []
            for img in images:
                h_padding = max_height - img.shape[1]
                w_padding = max_width - img.shape[2]
                
                if h_padding > 0 or w_padding > 0:
                    pad_top = h_padding // 2
                    pad_bottom = h_padding - pad_top
                    pad_left = w_padding // 2
                    pad_right = w_padding - pad_left
                    
                    img = torch.nn.functional.pad(
                        img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                    )
                padded_images.append(img)
            images = padded_images
        
        # Stack all images
        preprocessed = torch.stack(images)
        
        # Ensure correct shape when single image
        if len(pil_images) == 1:
            if preprocessed.dim() == 3:
                preprocessed = preprocessed.unsqueeze(0)
        
        # Move to device
        preprocessed = preprocessed.to(device)
        
        return preprocessed
    
    def extract_vggt_features(self, images: torch.Tensor) -> dict:
        """
        Extract depth and point maps using VGGT model.
        Simple implementation following test_vggt.py.
        
        Args:
            images: torch.Tensor [S, 3, H, W] preprocessed images
        
        Returns:
            dict with 'depth' and 'world_points'
        """
        if not self.use_vggt or self.vggt_model is None:
            return None
        
        # Check input images for NaN/Inf before processing
        #print(f"[VGGT] Input images shape: {images.shape}, dtype: {images.dtype}, device: {images.device}")
        #print(f"[VGGT] Input images range: min={images.min().item():.6f}, max={images.max().item():.6f}, mean={images.mean().item():.6f}")
        
        #nan_count = torch.isnan(images).sum().item()
        #inf_count = torch.isinf(images).sum().item()
        #if nan_count > 0:
        #    print(f"  ⚠ ERROR: Input images contain {nan_count} NaN values!")
        #    print(f"     NaN locations: {torch.isnan(images).nonzero(as_tuple=False)[:10]}")  # Show first 10
        #if inf_count > 0:
        #    print(f"  ⚠ ERROR: Input images contain {inf_count} Inf values!")
        #    print(f"     Inf locations: {torch.isinf(images).nonzero(as_tuple=False)[:10]}")  # Show first 10
        
        #if nan_count > 0 or inf_count > 0:
        #    print(f"  ⚠ WARNING: Cleaning NaN/Inf from input images")
        #    images = torch.nan_to_num(images, nan=0.0, posinf=1.0, neginf=0.0)
        #    # Re-check after cleaning
        #    nan_count_after = torch.isnan(images).sum().item()
        #    inf_count_after = torch.isinf(images).sum().item()
        #    print(f"  → After cleaning: NaN={nan_count_after}, Inf={inf_count_after}")
        #    print(f"  → New range: min={images.min().item():.6f}, max={images.max().item():.6f}")
        
        device = images.device
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        
        # VGGT model is already on the correct device from initialization
        # Just verify it matches the input device
        vggt_device = next(self.vggt_model.parameters()).device
        if vggt_device != device:
            print(f"[VGGT] Warning: Model on {vggt_device} but input on {device}, moving model...")
            self.vggt_model = self.vggt_model.to(device)
        
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=dtype, enabled=(device.type == 'cuda')):
                predictions = self.vggt_model(images)
        
        # Debug: Print all keys and shapes in predictions
        #print(f"[VGGT] predictions keys: {list(predictions.keys())}")
        #for key, value in predictions.items():
        #    if isinstance(value, torch.Tensor):
        #        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        #        # Check for NaN/Inf
        #        if torch.isnan(value).any():
        #            print(f"    ⚠ NaN detected in {key}")
        #        if torch.isinf(value).any():
        #            print(f"    ⚠ Inf detected in {key}")
        #    else:
        #        print(f"  {key}: type={type(value)}, value={value}")
        
        # Return only depth and world_points
        result = {}
        if 'depth' in predictions:
            result['depth'] = predictions['depth']
        if 'world_points' in predictions:
            result['world_points'] = predictions['world_points']
        
        return result
    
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
        # VGGT Feature Extraction (if enabled) - Only process first batch
        # ============================================================================ #
        vggt_features = None
        debug = False
        if self.use_vggt and "raw_eagle_images_1" in inputs and "eagle_pixel_values" in inputs and debug == True:
            self.debug_vggt_images(inputs)
        
        has_raw_images = "raw_eagle_images_1" in inputs
        has_eagle_pixel = "eagle_pixel_values" in inputs
        #print(f"use_vggt: {self.use_vggt} {self.use_vggt == True}")
        #print(f"raw_eagle_images_1 in inputs: {has_raw_images} {has_raw_images == True}")
        #print(f"eagle_pixel_values in inputs: {has_eagle_pixel} {has_eagle_pixel == True}")
        #print(f"debug: {debug} {debug == False}")

        if self.use_vggt and "raw_eagle_images_1" in inputs and "eagle_pixel_values" in inputs and debug == False:
            #print(f"In forward function, use_vggt: {self.use_vggt}")
            vggt_features = self.vggt_features(inputs)
        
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
        
        # Pass VGGT features to action head if available
        action_head_outputs = self.action_head(
            backbone_outputs, 
            action_inputs, 
            backbone_outputs_2,
            vggt_features=vggt_features  # Pass VGGT features to action head
        )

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
        
        # Two-stage training parameters
        training_stage = kwargs.pop("training_stage", "stage2")
        qformer_checkpoint_path = kwargs.pop("qformer_checkpoint_path", None)
        freeze_qformer_stage2 = kwargs.pop("freeze_qformer_stage2", False)
        
        # Time configuration for inputs
        qformer_input_time = kwargs.pop("qformer_input_time", "current")
        flare_input_time = kwargs.pop("flare_input_time", "future")
        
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

        # VGGT parameters
        use_vggt = kwargs.pop("use_vggt", True)
        vggt_model_name = kwargs.pop("vggt_model_name", "facebook/VGGT-1B")
        vggt_output_type = kwargs.pop("vggt_output_type", "both")
        
        # VGGT feature integration parameters
        use_vggt_depth_feature = kwargs.pop("use_vggt_depth_feature", False)
        use_vggt_world_points_feature = kwargs.pop("use_vggt_world_points_feature", False)
        vggt_num_images = kwargs.pop("vggt_num_images", 1)
        num_depth_tokens = kwargs.pop("num_depth_tokens", 32)
        num_world_points_tokens = kwargs.pop("num_world_points_tokens", 32)
        vggt_feature_dim = kwargs.pop("vggt_feature_dim", 1024)
        vggt_depth_loss_lambda = kwargs.pop("vggt_depth_loss_lambda", 0.2)
        vggt_world_points_loss_lambda = kwargs.pop("vggt_world_points_loss_lambda", 0.2)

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
                "flare_input_time": flare_input_time,
                # VGGT feature integration
                "use_vggt_depth_feature": use_vggt_depth_feature,
                "use_vggt_world_points_feature": use_vggt_world_points_feature,
                "vggt_num_images": vggt_num_images,
                "num_depth_tokens": num_depth_tokens,
                "num_world_points_tokens": num_world_points_tokens,
                "vggt_feature_dim": vggt_feature_dim,
                "vggt_depth_loss_lambda": vggt_depth_loss_lambda,
                "vggt_world_points_loss_lambda": vggt_world_points_loss_lambda,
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
            }

            if "nvidia/GR00T-N1.5-3B" in pretrained_model_name_or_path:
                key_mapping = {
                    "action_head.future_tokens.weight": "action_head.future_tokens.weight_l",
                }

       
        
        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, \
                action_head_update=update_action_head_cfg, key_mapping=key_mapping, **kwargs
        )

        # ============================================================================ #
        # Load VGGT model if enabled
        # ============================================================================ #
        if use_vggt:
            if not VGGT_AVAILABLE:
                raise ImportError(
                    "VGGT is not available. Please install it with: "
                    "pip install -e /sjw_alinlab1/home/jungwook/vggt"
                )
            print(f"[VGGT] Initializing VGGT model: {vggt_model_name}")
            
            # Determine device (same as other models in GR00T)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # Load VGGT model
            print(f"[VGGT] Loading model to {device}...")
            pretrained_model.vggt_model = VGGT.from_pretrained(vggt_model_name)
            pretrained_model.vggt_model = pretrained_model.vggt_model.to(device)
            pretrained_model.vggt_model.eval()  # Always in eval mode
            
            # Freeze VGGT parameters (we don't train it)
            for param in pretrained_model.vggt_model.parameters():
                param.requires_grad = False
            
            print(f"[VGGT] Model loaded and frozen on {device}")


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
            # QFormer configs
            action_head_cfg.use_qformer = use_qformer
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
            action_head_cfg.flare_input_time = flare_input_time

            action_head_cfg.use_vggt_depth_feature = use_vggt_depth_feature
            action_head_cfg.use_vggt_world_points_feature = use_vggt_world_points_feature
            action_head_cfg.vggt_num_images = vggt_num_images
            action_head_cfg.num_depth_tokens = num_depth_tokens
            action_head_cfg.num_world_points_tokens = num_world_points_tokens
            action_head_cfg.vggt_feature_dim = vggt_feature_dim
            action_head_cfg.vggt_depth_loss_lambda = vggt_depth_loss_lambda
            action_head_cfg.vggt_world_points_loss_lambda = vggt_world_points_loss_lambda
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

            pretrained_model.action_head = FlowmatchingActionHead(action_head_cfg)
            
            # ============================================================================ #
            # METHOD 2: Load QFormer weights separately (without resume)
            # - For Stage2, if qformer_checkpoint_path is provided, load QFormer weights
            # - This preserves ONLY QFormer weights from Stage1 checkpoint
            # - All other training states (optimizer, scheduler, step) start fresh
            # ============================================================================ #
            if training_stage == "stage2" and qformer_checkpoint_path is not None and use_qformer:
                print(f"Stage2: Loading QFormer weights from {qformer_checkpoint_path}")
                import os
                import json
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
        
        # Two-stage training parameters
        training_stage = kwargs.pop("training_stage", "stage2")
        freeze_qformer_stage2 = kwargs.pop("freeze_qformer_stage2", False)
        qformer_checkpoint_path = kwargs.pop("qformer_checkpoint_path", None)
        
        # Time configuration for inputs
        qformer_input_time = kwargs.pop("qformer_input_time", "current")
        flare_input_time = kwargs.pop("flare_input_time", "future")
        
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

        # VGGT feature integration parameters
        use_vggt_depth_feature = kwargs.pop("use_vggt_depth_feature", False)
        use_vggt_world_points_feature = kwargs.pop("use_vggt_world_points_feature", False)
        vggt_num_images = kwargs.pop("vggt_num_images", 1)
        num_depth_tokens = kwargs.pop("num_depth_tokens", 64)
        num_world_points_tokens = kwargs.pop("num_world_points_tokens", 0)
        vggt_feature_dim = kwargs.pop("vggt_feature_dim", 1024)
        vggt_depth_loss_lambda = kwargs.pop("vggt_depth_loss_lambda", 0.0)
        vggt_world_points_loss_lambda = kwargs.pop("vggt_world_points_loss_lambda", 0.0)


        update_action_head_cfg = {
                "num_target_vision_tokens": vision_token_num,
                "flare_loss_lambda": flare_loss_lambda,
                "flare_align_layers": flare_align_layers,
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
                "qformer_checkpoint_path": qformer_checkpoint_path,                # Time configuration for inputs
                "qformer_input_time": qformer_input_time,
                "flare_input_time": flare_input_time,
                # VGGT feature integration
                "use_vggt_depth_feature": use_vggt_depth_feature,
                "use_vggt_world_points_feature": use_vggt_world_points_feature,
                "vggt_num_images": vggt_num_images,
                "num_depth_tokens": num_depth_tokens,
                "num_world_points_tokens": num_world_points_tokens,
                "vggt_feature_dim": vggt_feature_dim,
                "vggt_depth_loss_lambda": vggt_depth_loss_lambda,
                "vggt_world_points_loss_lambda": vggt_world_points_loss_lambda,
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

    def vggt_features(self, inputs: dict) -> dict:
        """
        Extract VGGT features from raw eagle images.
        
        Args:
            inputs: Dictionary containing 'raw_eagle_images_1' (List[PIL.Image])
        
        Returns:
            dict: Dictionary containing:
                - 'depth_feature': torch.Tensor of shape [B, S-1, ...]
                - 'world_points_feature': torch.Tensor of shape [B, S-1, ...]
        """
        if not self.use_vggt or self.vggt_model is None:
            return None
        
        pil_images = inputs["raw_eagle_images_1"]  # Flattened list: [B*S images]
        
        # Reshape to [B, S]
        S = 3  # Number of images per batch item
        B = len(pil_images) // S
        
        if B * S != len(pil_images):
            print(f"[VGGT] Warning: Cannot evenly divide {len(pil_images)} images into groups of {S}")
            return None
        
        # Reshape PIL images list into [B, S] structure and exclude last image from each batch
        images_to_process = []
        for b in range(B):
            batch_images = pil_images[b*S : (b+1)*S]
            # Take only first S-1 images (exclude last image)
            images_to_process.extend(batch_images[:-1])  # Add S-1 images
        
        # Now images_to_process has [B*(S-1)] images
        # Preprocess all images at once
        images_preprocessed = self._preprocess_pil_images_for_vggt(images_to_process)  # [B*(S-1), 3, H, W]
        
        # Reshape to [B, S-1, 3, H, W]
        C, H, W = images_preprocessed.shape[1], images_preprocessed.shape[2], images_preprocessed.shape[3]
        images_preprocessed = images_preprocessed.view(B, S-1, C, H, W)
        
        # Extract VGGT features in one forward pass
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=dtype, enabled=(device.type == 'cuda')):
                predictions = self.vggt_model(images_preprocessed)  # [B, S-1, ...]
        
        # Extract features (feature_only=True so we get depth_feature and world_points_feature)
        result = {}
        if 'depth_feature' in predictions:
            result['depth_feature'] = predictions['depth_feature']  # [B, S-1, ...]
            #print(f"depth_feature shape: {predictions['depth_feature'].shape}")
            #depth_feature shape: torch.Size([32, 2, 128, 518, 518])
            #torch.Size([32, 2, 128, 296, 296])
            # torch.Size([32, 2, 1024, 19, 19])
        if 'world_points_feature' in predictions:
            result['world_points_feature'] = predictions['world_points_feature']  # [B, S-1, ...]
            #print(f"world_points_feature shape: {predictions['world_points_feature'].shape}")
            #world_points_feature shape: torch.Size([32, 2, 128, 518, 518])
        # Debug: Save depth map (not feature)
        if 'depth' in predictions:
            try:
                import os
                from datetime import datetime
                debug_dir = "/sjw_alinlab1/home/jungwook/Isaac-GR00T/vggt_debug/try11"
                os.makedirs(debug_dir, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                depth = predictions['depth'][0, 0, :, :, 0].cpu().numpy()  # [H, W]
                if not (np.isnan(depth).any() or np.isinf(depth).any()):
                    d_min, d_max = depth.min(), depth.max()
                    if d_max > d_min:
                        depth_norm = ((depth - d_min) / (d_max - d_min) * 255).astype(np.uint8)
                        Image.fromarray(depth_norm, mode='L').save(
                            os.path.join(debug_dir, f"{timestamp}_depth.png")
                        )
                        print(f"✓ Saved depth map to {debug_dir}")
            except Exception as e:
                print(f"Debug save failed: {e}")



        return result

    def debug_vggt_images(self, inputs: torch.Tensor) -> None:
        pil_images = inputs["raw_eagle_images_1"]  # Flattened list: [B*S images]
        eagle_pixel_values = inputs["eagle_pixel_values"]  # [B, S, C, H, W] or [B*S, C, H, W]
        #print(f"eagle_pixel_values shape: {eagle_pixel_values.shape}") #eagle_pixel_values shape: torch.Size([96, 3, 224, 224])
        #print(f"pil_images len: {len(pil_images)}") #pil_images len: 96
        # Infer B and S from eagle_pixel_values shape and PIL images count
        # eagle_pixel_values shape: [B*S, C, H, W] or [B, S, C, H, W]
        # pil_images: List with B*S images
        
        total_pil_images = len(pil_images)
        pixel_values_shape = eagle_pixel_values.shape
        
        if len(pixel_values_shape) == 5:
            # [B, S, C, H, W]
            B, S = pixel_values_shape[0], pixel_values_shape[1]
        elif len(pixel_values_shape) == 4:
            # [B*S, C, H, W] - infer S from total PIL images count
            # S = total_pil_images / eagle_pixel_values.shape[0]
            flat_batch_size = pixel_values_shape[0]  # B*S
            # Try to infer from eagle_image_grid_thw
            if "eagle_image_grid_thw" in inputs:
                grid = inputs["eagle_image_grid_thw"]
                if len(grid.shape) >= 2:
                    S = int(grid.shape[1])
                    B = flat_batch_size // S if S > 0 else 0
                else:
                    S = 2  # Default fallback
                    B = flat_batch_size // S if S > 0 else 0
            else:
                # Default: assume S=3 (common case)
                S = 3
                B = flat_batch_size // S if S > 0 else 0
        else:
            print(f"[VGGT] Warning: Unexpected eagle_pixel_values shape: {pixel_values_shape}, skipping VGGT")
            B, S = 0, 0
        
        #print(f"[VGGT] eagle_pixel_values shape: {pixel_values_shape}, total PIL images: {total_pil_images}, inferred B={B}, S={S}")
        
        if B > 0 and S > 0:
            #print(f"[VGGT] Detected B={B}, S={S} (total {len(pil_images)} images)")
            
            # Only process first batch (b=0): take first S images
            first_batch_images = pil_images[3:3+S]
            #batch_images = pil_images
            #print(f"  → Processing first batch only: {len(first_batch_images)} images")
            
            # Preprocess PIL Images (same as test_vggt.py)
            images_preprocessed = self._preprocess_pil_images_for_vggt(first_batch_images)
            print(f"  → Preprocessed to shape: {images_preprocessed.shape}")
            
            # Extract VGGT features
            vggt_features = self.extract_vggt_features(images_preprocessed)
            
            if vggt_features is not None:
                #print(f"  → VGGT outputs:")
                #if 'depth' in vggt_features:
                    #print(f"     depth: {vggt_features['depth'].shape}")
                #if 'world_points' in vggt_features:
                    #print(f"     world_points: {vggt_features['world_points'].shape}")
                
                # Debug: Save first result
                try:
                    import os
                    from datetime import datetime
                    
                    debug_dir = "/sjw_alinlab1/home/jungwook/Isaac-GR00T/vggt_debug/try10"
                    os.makedirs(debug_dir, exist_ok=True)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    
                    print(f"[VGGT Debug] Saving to: {debug_dir}")
                    print(f"[VGGT Debug] vggt_features keys: {list(vggt_features.keys())}")
                    
                    # Save all input images #0: left image, #1: right image, #2: wrist image
                    #for idx, img in enumerate(batch_images):
                    #    img.save(os.path.join(debug_dir, f"{timestamp}_input_all_b0_s{idx}.png"))
                    #print(f"  ✓ Saved all {len(batch_images)} input images")
                    
                    # Save first input image
                    first_batch_images[0].save(os.path.join(debug_dir, f"{timestamp}_input_b0_s0.png"))
                    print(f"  ✓ Saved input image")
                    
                    # Save depth map (b=0, s=0)
                    if 'depth' in vggt_features:
                        depth = vggt_features['depth'][0, 0, :, :, 0].cpu().numpy()
                        if not (np.isnan(depth).any() or np.isinf(depth).any()):
                            depth_min, depth_max = depth.min(), depth.max()
                            if depth_max > depth_min:
                                depth_norm = ((depth - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
                                Image.fromarray(depth_norm, mode='L').save(
                                    os.path.join(debug_dir, f"{timestamp}_depth_b0_s0.png")
                                )
                                #print(f"     Depth range: {depth_min:.3f}m ~ {depth_max:.3f}m")
                    
                    # Save point map (b=0, s=0)
                    if 'world_points' in vggt_features:
                        points = vggt_features['world_points'][0, 0].cpu().numpy()
                        if not (np.isnan(points).any() or np.isinf(points).any()):
                            points_norm = np.zeros_like(points, dtype=np.uint8)
                            for i in range(3):
                                pmin, pmax = points[:, :, i].min(), points[:, :, i].max()
                                if pmax > pmin:
                                    points_norm[:, :, i] = ((points[:, :, i] - pmin) / (pmax - pmin) * 255).astype(np.uint8)
                            Image.fromarray(points_norm, mode='RGB').save(
                                os.path.join(debug_dir, f"{timestamp}_points_b0_s0.png")
                            )
                    
                    #print(f"  ✓ Debug outputs saved to: {debug_dir}")
                except Exception as e:
                    print(f"  ⚠ Debug save failed: {e}")
                    import traceback
                    traceback.print_exc()
    # ============================================================================ #
# register
AutoConfig.register("gr00t_n1_5", GR00T_N1_5_Config)
AutoModel.register(GR00T_N1_5_Config, GR00T_N1_5)
