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
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel, AutoTokenizer
from transformers.feature_extraction_utils import BatchFeature

from .action_head.flow_matching_action_head_flare_vggt_qformer_action_dit_discrete import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from .backbone import EagleBackbone
from transformers import AutoProcessor, SiglipTextModel
import re
# VGGT imports
try:
    from vggt.models.vggt import VGGT
    from PIL import Image
    from torchvision import transforms as TF
    VGGT_AVAILABLE = True
except ImportError:
    VGGT_AVAILABLE = False
    print("Warning: VGGT not available. Install with: pip install -e /sjw_alinlab1/home/jungwook/vggt")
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
    
    # VGGT configuration (vision tokens for QFormer)
    use_vggt: bool = field(default=True, metadata={"help": "Whether to use VGGT for vision tokens."})
    vggt_model_name: str = field(default="facebook/VGGT-1B", metadata={"help": "VGGT model name or path."})
    vggt_output_type: str = field(default="both", metadata={"help": "VGGT output type: 'depth', 'point', or 'both'."})
    use_vggt_depth_feature: bool = field(default=True, metadata={"help": "Whether to use VGGT depth features."})
    use_vggt_world_points_feature: bool = field(default=True, metadata={"help": "Whether to use VGGT world points features."})
    vggt_num_images: int = field(default=2, metadata={"help": "Number of images to use from VGGT features."})
    vggt_feature_dim: int = field(default=1024, metadata={"help": "Dimension of VGGT features."})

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

        if action_head_update is not None and "qformer_text_token_count" in action_head_update:
            config.backbone_cfg["qformer_text_token_count"] = action_head_update["qformer_text_token_count"]

        self.backbone = EagleBackbone(**config.backbone_cfg)
        
        # Initialize SigLIP-2 text config (models will be loaded in from_pretrained)
        self.siglip2_model_id = "google/siglip2-large-patch16-256"
        self.siglip2_text_token_count = 32
        self.siglip2_processor = None
        self.siglip2_text_model = None
        
        # Initialize VGGT config (vision tokens will be loaded in from_pretrained)
        self.use_vggt = getattr(config, "use_vggt", True)
        self.vggt_model = None
        self.vggt_model_name = getattr(config, "vggt_model_name", "facebook/VGGT-1B")
        
        # Eagle tokenizer will be loaded in from_pretrained
        self.eagle_tokenizer = None
        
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
    
    def _preprocess_pil_images_for_vggt(self, pil_images: list) -> torch.Tensor:
        """
        Preprocess PIL Images for VGGT using the same logic as load_and_preprocess_images.
        This version directly processes PIL images without disk I/O.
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
        mode = "crop"
        
        for img in pil_images:
            if img.mode == "RGBA":
                background = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(background, img)
            img = img.convert("RGB")
            width, height = img.size
            if mode == "pad":
                if width >= height:
                    new_width = target_size
                    new_height = round(height * (new_width / width) / 14) * 14
                else:
                    new_height = target_size
                    new_width = round(width * (new_height / height) / 14) * 14
            else:
                new_width = target_size
                new_height = round(height * (new_width / width) / 14) * 14
            img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
            img = to_tensor(img)
            if mode == "crop" and new_height > target_size:
                start_y = (new_height - target_size) // 2
                img = img[:, start_y : start_y + target_size, :]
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
        
        preprocessed = torch.stack(images)
        if len(pil_images) == 1 and preprocessed.dim() == 3:
            preprocessed = preprocessed.unsqueeze(0)
        return preprocessed.to(device)

    def vggt_features(self, inputs: dict) -> dict:
        """
        Extract VGGT depth/world point features from raw eagle images.
        """
        if not self.use_vggt or self.vggt_model is None:
            return None
        if "raw_eagle_images_1" not in inputs:
            return None
        
        pil_images = inputs["raw_eagle_images_1"]
        S = self.config.vggt_num_images

        #print(f"S: {S}, pil_images: {len(pil_images)}")
        
        B = len(pil_images) // S
        if B * S != len(pil_images):
            print(f"[VGGT] Warning: Cannot evenly divide {len(pil_images)} images into groups of {S}")
            return None
        #images_to_process = []
        #for b in range(B):
        #    batch_images = pil_images[b * S : (b + 1) * S]
        #    images_to_process.extend(batch_images)
        images_to_process = pil_images
        images_preprocessed = self._preprocess_pil_images_for_vggt(images_to_process)
        C, H, W = images_preprocessed.shape[1], images_preprocessed.shape[2], images_preprocessed.shape[3]
        images_preprocessed = images_preprocessed.view(B, S, C, H, W)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                predictions = self.vggt_model(images_preprocessed)
        
        result = {}
        result["depth_feature"] = predictions["depth_feature"]
        #print(f"result['depth_feature'].shape: {result['depth_feature'].shape}")

        return result

    def _vggt_vision_tokens(self, inputs: dict) -> torch.Tensor:
        if not self.use_vggt:
            return None
        if not VGGT_AVAILABLE or self.vggt_model is None:
            raise ImportError("VGGT not available or not initialized.")
        
        vggt_features = self.vggt_features(inputs)
        if not vggt_features:
            return None
        
        tokens = []
        def _flatten(feature: torch.Tensor):
            if feature is None or feature.dim() != 5:
                return None
            B, S, C, H, W = feature.shape
            use_images = min(S, getattr(self.config, "vggt_num_images", S))
            feature = feature[:, :use_images, :, :, :]
            B, S, C, H, W = feature.shape
            feature = feature.reshape(B * S, C, H, W)
            feature = feature.permute(0, 2, 3, 1).contiguous().reshape(B * S, H * W, C)
            return feature
        
        tokens.append(_flatten(vggt_features["depth_feature"]))
        
        if not tokens:
            return None
        if len(tokens) == 1:
            return tokens[0]
        return torch.cat(tokens, dim=1)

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

        # Process vision (VGGT) + text (SigLIP-2)
        vggt_vision_tokens = self._vggt_vision_tokens(inputs)
        siglip2_text_tokens, siglip2_text_attention_mask = self._process_siglip2_text(backbone_inputs)
        #print("self.action_head.config.training_stage:", self.action_head.config.training_stage)
        # Stage2: Use full backbone features with Eagle VL model
        # Stage1: Use only SigLIP-2 tokens for QFormer training
        if self.action_head.config.training_stage == "stage2":
            backbone_outputs = self.backbone(backbone_inputs)
        else:
            # Stage1: Create dummy backbone_outputs without running backbone
            backbone_outputs = BatchFeature({})
        
        backbone_outputs["siglip2_text_tokens"] = siglip2_text_tokens
        backbone_outputs["siglip2_text_attention_mask"] = siglip2_text_attention_mask
        backbone_outputs["vggt_vision_tokens"] = vggt_vision_tokens

        backbone_outputs_2 = None

        action_head_outputs = self.action_head(backbone_outputs, action_inputs, backbone_outputs_2)

        #self.validate_data(action_head_outputs, backbone_outputs, is_training=True)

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

    def _process_siglip2_text(self, backbone_inputs: BatchFeature):
        """Process SigLIP-2 text encoding (vision tokens come from VGGT)."""
        input_ids = backbone_inputs["eagle_input_ids"]
        decoded_text = self.eagle_tokenizer.batch_decode(
            input_ids, skip_special_tokens=True
        )
        
        new_decoded_text = []
        for text in decoded_text:
            if "user\n" in text:
                text = text.split("user\n", 1)[1]
            if "assistant" in text:
                text = text.split("assistant", 1)[0]
            text = re.sub(r"<image \d+>", "", text)
            text = text.strip()
            if not text:
                text = "empty"
            new_decoded_text.append(text)
        decoded_text = new_decoded_text
        #print("decoded_text:", decoded_text)
        # Tokenize text for SigLIP-2
        siglip2_text_inputs = self.siglip2_processor.tokenizer(
            decoded_text,
            padding="max_length",
            truncation=True,
            max_length=self.siglip2_text_token_count,
            return_tensors="pt",
        )
        siglip2_text_inputs = {k: v.to(device=input_ids.device) for k, v in siglip2_text_inputs.items()}
        siglip2_text_attention_mask = siglip2_text_inputs.get("attention_mask")
        if siglip2_text_attention_mask is None:
            siglip2_text_attention_mask = torch.ones_like(siglip2_text_inputs["input_ids"])
        
        with torch.no_grad():
            # Debug: Check text model input
            #print(f"[gr00t_n1_5] Before siglip2_text_model:")
            #print(f"  text_inputs dtype: {siglip2_text_inputs['input_ids'].dtype}")
            #print(f"  text_inputs[0,:5] = {siglip2_text_inputs['input_ids'][0,:5]}")
            #print(f"  siglip2_text_model dtype: {next(self.siglip2_text_model.parameters()).dtype}")
            #first_text_param = next(self.siglip2_text_model.parameters())
            #print(f"  First text model param shape={first_text_param.shape} dtype={first_text_param.dtype}")
            #print(f"  First text model param[:5] = {first_text_param.flatten()[:5]}")
            
            siglip2_text_outputs = self.siglip2_text_model(
                **siglip2_text_inputs, output_hidden_states=False, return_dict=True
            )
            siglip2_text_tokens = siglip2_text_outputs.last_hidden_state
            
            # Debug: Check text model output
            #print(f"[gr00t_n1_5] After siglip2_text_model:")
            #print(f"  siglip2_text_tokens shape={siglip2_text_tokens.shape} dtype={siglip2_text_tokens.dtype}")
            #print(f"  siglip2_text_tokens min={siglip2_text_tokens.min().item():.4f} max={siglip2_text_tokens.max().item():.4f}")
            #print(f"  siglip2_text_tokens[0,0,:5] = {siglip2_text_tokens[0,0,:5]}")
            #print(f"  Has NaN: {torch.isnan(siglip2_text_tokens).any().item()}")
            
            # Debug: Check vision model input
            #print(f"[gr00t_n1_5] Before siglip2_vision_model:")
            #print(f"  pixel_values shape={pixel_values.shape} dtype={pixel_values.dtype}")
            #print(f"  pixel_values min={pixel_values.min().item():.4f} max={pixel_values.max().item():.4f} mean={pixel_values.mean().item():.4f}")
            #print(f"  pixel_values[0,0,0,:5] = {pixel_values[0,0,0,:5]}")
            #print(f"  siglip2_vision_model dtype: {next(self.siglip2_vision_model.parameters()).dtype}")
            #first_vision_param = next(self.siglip2_vision_model.parameters())
            #print(f"  First vision model param shape={first_vision_param.shape} dtype={first_vision_param.dtype}")
            #print(f"  First vision model param[:5] = {first_vision_param.flatten()[:5]}")
            

            
            # Debug: Check vision model output
            #print(f"[gr00t_n1_5] After siglip2_vision_model:")
            #print(f"  siglip2_vision_tokens shape={siglip2_vision_tokens.shape} dtype={siglip2_vision_tokens.dtype}")
            #print(f"  siglip2_vision_tokens min={siglip2_vision_tokens.min().item():.4f} max={siglip2_vision_tokens.max().item():.4f}")
            #print(f"  siglip2_vision_tokens[0,0,:5] = {siglip2_vision_tokens[0,0,:5]}")
            #print(f"  Has NaN: {torch.isnan(siglip2_vision_tokens).any().item()}")
        
        return siglip2_text_tokens, siglip2_text_attention_mask
    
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
        qformer_use_siglip_vl_fusion = kwargs.pop("qformer_use_siglip_vl_fusion", True)
        qformer_vl_fusion_num_layers = kwargs.pop("qformer_vl_fusion_num_layers", 4)
        qformer_vl_fusion_num_heads = kwargs.pop("qformer_vl_fusion_num_heads", 8)
        qformer_vl_fusion_head_dim = kwargs.pop("qformer_vl_fusion_head_dim", 192)
        qformer_vl_fusion_dropout = kwargs.pop("qformer_vl_fusion_dropout", 0.0)
        qformer_hidden_dim = kwargs.pop("qformer_hidden_dim", 1024)
        qformer_vision_embed_dim = kwargs.pop("qformer_vision_embed_dim", 1024)
        qformer_text_embed_dim = kwargs.pop("qformer_text_embed_dim", 1024)
        siglip2_images_per_batch = kwargs.pop("siglip2_images_per_batch", 3)
        
        # VGGT vision parameters
        use_vggt = kwargs.pop("use_vggt", True)
        vggt_model_name = kwargs.pop("vggt_model_name", "facebook/VGGT-1B")
        vggt_output_type = kwargs.pop("vggt_output_type", "both")
        use_vggt_depth_feature = kwargs.pop("use_vggt_depth_feature", True)
        use_vggt_world_points_feature = kwargs.pop("use_vggt_world_points_feature", True)
        vggt_num_images = kwargs.pop("vggt_num_images", 2)
        vggt_feature_dim = kwargs.pop("vggt_feature_dim", 1024)
        
        
        # Two-stage training parameters
        training_stage = kwargs.pop("training_stage", "stage2")
        qformer_checkpoint_path = kwargs.pop("qformer_checkpoint_path", None)
        freeze_qformer_stage2 = kwargs.pop("freeze_qformer_stage2", False)
        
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
                "qformer_use_siglip_vl_fusion": qformer_use_siglip_vl_fusion,
                "qformer_vl_fusion_num_layers": qformer_vl_fusion_num_layers,
                "qformer_vl_fusion_num_heads": qformer_vl_fusion_num_heads,
                "qformer_vl_fusion_head_dim": qformer_vl_fusion_head_dim,
                "qformer_vl_fusion_dropout": qformer_vl_fusion_dropout,
                "qformer_hidden_dim": qformer_hidden_dim,
                "qformer_vision_embed_dim": qformer_vision_embed_dim,
                "qformer_text_embed_dim": qformer_text_embed_dim,
                "siglip2_images_per_batch": siglip2_images_per_batch,
                # Two-stage training
                "training_stage": training_stage,
                "freeze_qformer_stage2": freeze_qformer_stage2,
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
                "use_vggt": use_vggt,
                "vggt_model_name": vggt_model_name,
                "vggt_output_type": vggt_output_type,
                "use_vggt_depth_feature": use_vggt_depth_feature,
                "use_vggt_world_points_feature": use_vggt_world_points_feature,
                "vggt_num_images": vggt_num_images,
                "vggt_feature_dim": vggt_feature_dim,
            }

            if "nvidia/GR00T-N1.5-3B" in pretrained_model_name_or_path:
                key_mapping = {
                    "action_head.future_tokens.weight": "action_head.future_tokens.weight_l",
                }

        kwargs["use_vggt"] = use_vggt
        kwargs["vggt_model_name"] = vggt_model_name
        kwargs["vggt_output_type"] = vggt_output_type
        kwargs["use_vggt_depth_feature"] = use_vggt_depth_feature
        kwargs["use_vggt_world_points_feature"] = use_vggt_world_points_feature
        kwargs["vggt_num_images"] = vggt_num_images
        kwargs["vggt_feature_dim"] = vggt_feature_dim
        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, \
                action_head_update=update_action_head_cfg, key_mapping=key_mapping, **kwargs
        )

        # ============================================================================ #
        # Load SigLIP-2 text model (vision comes from VGGT)
        # ============================================================================ #
        print(f"[SigLIP-2] Loading text model: {pretrained_model.siglip2_model_id}")
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"[SigLIP-2] Loading processor...")
        pretrained_model.siglip2_processor = AutoProcessor.from_pretrained(
            pretrained_model.siglip2_model_id, trust_remote_code=True
        )
        
        print(f"[SigLIP-2] Loading text model to {device}...")
        pretrained_model.siglip2_text_model = SiglipTextModel.from_pretrained(
            pretrained_model.siglip2_model_id,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        pretrained_model.siglip2_text_model = pretrained_model.siglip2_text_model.to(device)
        pretrained_model.siglip2_text_model.eval()
        for param in pretrained_model.siglip2_text_model.parameters():
            param.requires_grad = False
        print(f"[SigLIP-2] Text model loaded and frozen on {device}")
        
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
            print(f"[VGGT] Loading model to {device}...")
            pretrained_model.vggt_model = VGGT.from_pretrained(vggt_model_name)
            pretrained_model.vggt_model = pretrained_model.vggt_model.to(device)
            pretrained_model.vggt_model.eval()
            for param in pretrained_model.vggt_model.parameters():
                param.requires_grad = False
            print(f"[VGGT] Model loaded and frozen on {device}")
        
        # ============================================================================ #
        # Load Eagle tokenizer
        # ============================================================================ #
        print(f"[Eagle] Loading tokenizer...")
        pretrained_model.eagle_tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model.backbone.eagle_model.config.text_config._name_or_path,
            trust_remote_code=True,
            use_fast=True,
        )
        print(f"[Eagle] Tokenizer loaded")

        # Handle action head initialization based on load_action_head flag
        if not load_action_head:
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
            action_head_cfg.qformer_loss_lambda = qformer_loss_lambda
            action_head_cfg.num_qformer_queries = num_qformer_queries
            action_head_cfg.num_reasoning_tokens = num_reasoning_tokens
            action_head_cfg.qformer_align_layers = qformer_align_layers
            action_head_cfg.qformer_num_layers = qformer_num_layers
            action_head_cfg.qformer_num_heads = qformer_num_heads
            action_head_cfg.qformer_dropout = qformer_dropout
            action_head_cfg.qformer_mlp_ratio = qformer_mlp_ratio
            action_head_cfg.qformer_use_siglip_vl_fusion = qformer_use_siglip_vl_fusion
            action_head_cfg.qformer_vl_fusion_num_layers = qformer_vl_fusion_num_layers
            action_head_cfg.qformer_vl_fusion_num_heads = qformer_vl_fusion_num_heads
            action_head_cfg.qformer_vl_fusion_head_dim = qformer_vl_fusion_head_dim
            action_head_cfg.qformer_vl_fusion_dropout = qformer_vl_fusion_dropout
            action_head_cfg.qformer_hidden_dim = qformer_hidden_dim
            action_head_cfg.qformer_vision_embed_dim = qformer_vision_embed_dim
            action_head_cfg.qformer_text_embed_dim = qformer_text_embed_dim
            action_head_cfg.siglip2_images_per_batch = siglip2_images_per_batch
            action_head_cfg.training_stage = training_stage
            action_head_cfg.freeze_qformer_stage2 = freeze_qformer_stage2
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
        
        # Two-stage training parameters
        training_stage = kwargs.pop("training_stage", "stage2")
        freeze_qformer_stage2 = kwargs.pop("freeze_qformer_stage2", False)
        qformer_checkpoint_path = kwargs.pop("qformer_checkpoint_path", None)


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
        qformer_use_siglip_vl_fusion = kwargs.pop("qformer_use_siglip_vl_fusion", True)
        qformer_vl_fusion_num_layers = kwargs.pop("qformer_vl_fusion_num_layers", 4)
        qformer_vl_fusion_num_heads = kwargs.pop("qformer_vl_fusion_num_heads", 8)
        qformer_vl_fusion_head_dim = kwargs.pop("qformer_vl_fusion_head_dim", 192)
        qformer_vl_fusion_dropout = kwargs.pop("qformer_vl_fusion_dropout", 0.0)
        qformer_hidden_dim = kwargs.pop("qformer_hidden_dim", 1024)
        qformer_vision_embed_dim = kwargs.pop("qformer_vision_embed_dim", 1024)
        qformer_text_embed_dim = kwargs.pop("qformer_text_embed_dim", 1024)
        siglip2_images_per_batch = kwargs.pop("siglip2_images_per_batch", 3)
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
                "qformer_use_siglip_vl_fusion": qformer_use_siglip_vl_fusion,
                "qformer_vl_fusion_num_layers": qformer_vl_fusion_num_layers,
                "qformer_vl_fusion_num_heads": qformer_vl_fusion_num_heads,
                "qformer_vl_fusion_head_dim": qformer_vl_fusion_head_dim,
                "qformer_vl_fusion_dropout": qformer_vl_fusion_dropout,
                "qformer_hidden_dim": qformer_hidden_dim,
                "qformer_vision_embed_dim": qformer_vision_embed_dim,
                "qformer_text_embed_dim": qformer_text_embed_dim,
                "siglip2_images_per_batch": siglip2_images_per_batch,
                # Two-stage training
                "training_stage": training_stage,
                "freeze_qformer_stage2": freeze_qformer_stage2,
                "qformer_checkpoint_path": qformer_checkpoint_path,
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
        print("vision_token_num:", vision_token_num, "num_reasoning_tokens:", num_reasoning_tokens, "num_qformer_queries:", num_qformer_queries)
        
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
