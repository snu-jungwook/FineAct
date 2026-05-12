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
import os
import re

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer, SiglipVisionModel, SiglipTextModel
from transformers.feature_extraction_utils import BatchFeature

import gr00t

DEFAULT_EAGLE_PATH = os.path.join(
    os.path.dirname(gr00t.__file__), "model", "backbone_siglip_emb_return", "eagle2_hg_model"
)


class EagleBackbone(nn.Module):

    def __init__(
        self,
        tune_llm: bool = False,
        tune_visual: bool = False,
        select_layer: int = -1,
        reproject_vision: bool = False,
        use_flash_attention: bool = False,
        load_bf16: bool = False,
        eagle_path: str | None = None,
        project_to_dim: int = 1536,
        qformer_text_token_count: int = 32,
        siglip2_model_id: str = "google/siglip2-large-patch16-256",
    ):
        """
        Args:
            tune_llm: whether to tune the LLM model (default: True)
            tune_visual: whether to tune the visual model (default: False)
        """
        super().__init__()
        assert not reproject_vision, "Reproject vision is not implemented here, set to False"

        config = AutoConfig.from_pretrained(DEFAULT_EAGLE_PATH, trust_remote_code=True)
        self.eagle_model = AutoModel.from_config(config, trust_remote_code=True)

        if project_to_dim is not None:
            self.eagle_linear = torch.nn.Linear(2048, project_to_dim)
        else:
            self.eagle_linear = torch.nn.Identity()

        # needed since we don't use these layers. Also saves compute
        while len(self.eagle_model.language_model.model.layers) > select_layer:  #len(self.eagle_model.language_model.model.layers)=28,  select_layer=12
            #print(f"Removing eagle LLM layer {len(self.eagle_model.language_model.model.layers)-1}, select_layer={select_layer} ", flush=True)
            self.eagle_model.language_model.model.layers.pop(-1)
        #print(f"Eagle LLM num layers: {len(self.eagle_model.language_model.model.layers)}, select_layer={select_layer}  ", flush=True)
        self.select_layer = select_layer
        self.image_token_index = getattr(self.eagle_model.config, "image_token_index", None)
        self.qformer_text_token_count = qformer_text_token_count
        self.siglip2_text_token_count = qformer_text_token_count

        self.eagle_tokenizer = AutoTokenizer.from_pretrained(
            self.eagle_model.config.text_config._name_or_path,
            trust_remote_code=True,
            use_fast=True,
        )

        print(f"Loading SigLIP-2 pretrained weights with Flash Attention 2...")

        # Processor 로드
        self.siglip2_processor = AutoProcessor.from_pretrained(
            siglip2_model_id, trust_remote_code=True
        )
        
        # Vision Model 로드 - low_cpu_mem_usage=False로 meta tensor 방지
        # This prevents empty meta tensor initialization from distributed training contexts
        print("Loading SigLIP-2 Vision Model with pretrained weights...")
        self.siglip2_vision_model = SiglipVisionModel.from_pretrained(
            siglip2_model_id,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            trust_remote_code=True,
        )
        
        # Text Model 로드 - low_cpu_mem_usage=False로 meta tensor 방지
        print("Loading SigLIP-2 Text Model with pretrained weights...")
        self.siglip2_text_model = SiglipTextModel.from_pretrained(
            siglip2_model_id,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            trust_remote_code=True,
        )

        # 모델 Freeze & Eval 모드
        self.siglip2_vision_model.requires_grad_(False).eval()
        self.siglip2_text_model.requires_grad_(False).eval()
        print("SigLIP-2 models loaded successfully with pretrained weights.")
        
        self.siglip2_image_size = getattr(
            self.siglip2_vision_model.config, "image_size", 256
        )
        

        self.set_trainable_parameters(tune_llm, tune_visual)

    def set_trainable_parameters(self, tune_llm: bool, tune_visual: bool):
        self.tune_llm = tune_llm
        self.tune_visual = tune_visual
        for p in self.parameters():
            p.requires_grad = True
        if not tune_llm:
            self.eagle_model.language_model.requires_grad_(False)
            self.siglip2_text_model.requires_grad_(False)
        if not tune_visual:
            self.eagle_model.vision_model.requires_grad_(False)
            self.eagle_model.mlp1.requires_grad_(False)
            self.siglip2_vision_model.requires_grad_(False)
        print(f"Tune backbone llm: {self.tune_llm}")
        print(f"Tune backbone visual: {self.tune_visual}")
        # Check if any parameters are still trainable. If not, print a warning.
        if not tune_llm and not tune_visual:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    print(f"Backbone trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No backbone trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if self.eagle_model.language_model and not self.tune_llm:
                self.eagle_model.language_model.eval()
            if self.eagle_model.vision_model and not self.tune_visual:
                self.eagle_model.vision_model.eval()
            self.siglip2_vision_model.eval()
            self.siglip2_text_model.eval()

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def _pack_text_tokens(self, text_embeds: torch.Tensor, text_mask: torch.Tensor, max_tokens: int):
        text_mask = text_mask.bool()
        batch_size, _, embed_dim = text_embeds.shape
        packed_embeds = text_embeds.new_zeros((batch_size, max_tokens, embed_dim))
        packed_mask = text_mask.new_zeros((batch_size, max_tokens))
        for i in range(batch_size):
            token_idx = torch.nonzero(text_mask[i], as_tuple=False).squeeze(-1)
            if token_idx.numel() == 0:
                continue
            token_idx = token_idx[:max_tokens]
            packed_embeds[i, : token_idx.numel()] = text_embeds[i, token_idx]
            packed_mask[i, : token_idx.numel()] = 1
        return packed_embeds, packed_mask

    def forward_eagle(self, vl_input: BatchFeature) -> BatchFeature:
        for k, v in vl_input.items():
            print("k", k)
        eagle_prefix = "eagle_"
        eagle_input = {
            k.removeprefix(eagle_prefix): v
            for k, v in vl_input.items()
            if k.startswith(eagle_prefix)
        }
        del eagle_input["image_sizes"]
      
        eagle_output, raw_vit_embeds = self.eagle_model(**eagle_input, output_hidden_states=True, return_dict=True)
        eagle_features = eagle_output.hidden_states[self.select_layer]

        eagle_features = self.eagle_linear(eagle_features)


        input_ids = eagle_input["input_ids"]

        decoded_text = self.eagle_tokenizer.batch_decode(
            input_ids, skip_special_tokens=True
        )

        # Clean decoded text to extract only task instructions
        new_decoded_text = []
        for text in decoded_text:
            if "user\n" in text:
                text = text.split("user\n", 1)[1]
            if "assistant" in text:
                text = text.split("assistant", 1)[0]
            text = re.sub(r'<image \d+>', '', text)
            text = text.strip()
            # Ensure non-empty text to avoid tokenization issues
            if not text:
                text = "empty"
            new_decoded_text.append(text)
        decoded_text = new_decoded_text
        print("decoded_text", decoded_text, "decoded length", len(decoded_text))
        
        # Use tokenizer directly for text-only encoding (processor is for multimodal)
        siglip2_text_inputs = self.siglip2_processor.tokenizer(
            decoded_text,
            padding="max_length",
            truncation=True,
            max_length=self.siglip2_text_token_count,
            return_tensors="pt",
        )
        for k, v in siglip2_text_inputs.items():
            print("siglip2_text_inputs", k, v.shape)
        # Move to device and ensure proper dtype
        siglip2_text_inputs = {k: v.to(device=input_ids.device) for k, v in siglip2_text_inputs.items()}
        siglip2_text_attention_mask = siglip2_text_inputs.get("attention_mask")

        print("siglip2_text_inputs[0,:]", siglip2_text_inputs["input_ids"][0,:])
        if siglip2_text_attention_mask is not None:
            print("siglip2_text_attention_mask[0,:]", siglip2_text_attention_mask[0,:])
        else:
            print("WARNING: siglip2_text_attention_mask is None, creating default mask")
            siglip2_text_attention_mask = torch.ones_like(siglip2_text_inputs["input_ids"])
            print("siglip2_text_attention_mask[0,:]", siglip2_text_attention_mask[0,:])
        # Process images
        pixel_values = eagle_input["pixel_values"]

        # Resize if needed
        if (
            pixel_values.shape[-1] != self.siglip2_image_size
            or pixel_values.shape[-2] != self.siglip2_image_size
        ):
            pixel_values = F.interpolate(
                pixel_values,
                size=(self.siglip2_image_size, self.siglip2_image_size),
                mode="bilinear",
                align_corners=False,
            )
        
        # Convert inputs to bfloat16 to match model dtype
        pixel_values = pixel_values.to(dtype=torch.bfloat16)
        siglip2_text_inputs = {k: v.to(dtype=torch.bfloat16 if v.dtype.is_floating_point else v.dtype) 
                               for k, v in siglip2_text_inputs.items()}
        
        with torch.no_grad():
            siglip2_text_outputs = self.siglip2_text_model(
                **siglip2_text_inputs, output_hidden_states=False, return_dict=True
            )

            if siglip2_text_outputs.last_hidden_state is None:
                print("siglip2_text_outputs.last_hidden_state is None")
                exit()
            siglip2_text_tokens = siglip2_text_outputs.last_hidden_state

            # Debug: Check vision model input
            print(f"[eagle_backbone.py] Before siglip2_vision_model:")
            print(f"  pixel_values shape={pixel_values.shape} dtype={pixel_values.dtype}")
            print(f"  pixel_values min={pixel_values.min().item():.4f} max={pixel_values.max().item():.4f} mean={pixel_values.mean().item():.4f}")
            print(f"  pixel_values[0,0,0,:5] = {pixel_values[0,0,0,:5]}")
            print(f"  siglip2_vision_model dtype: {next(self.siglip2_vision_model.parameters()).dtype}")
            # Sample model parameters
            first_param = next(self.siglip2_vision_model.parameters())
            print(f"  First model param shape={first_param.shape} dtype={first_param.dtype}")
            print(f"  First model param[:5] = {first_param.flatten()[:5]}")
            
            siglip2_vision_outputs = self.siglip2_vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True,
            )
            siglip2_vision_tokens = siglip2_vision_outputs.last_hidden_state
            
            # Debug: Check vision model output
            print(f"[eagle_backbone.py] After siglip2_vision_model:")
            print(f"  siglip2_vision_tokens shape={siglip2_vision_tokens.shape} dtype={siglip2_vision_tokens.dtype}")
            print(f"  siglip2_vision_tokens min={siglip2_vision_tokens.min().item():.4f} max={siglip2_vision_tokens.max().item():.4f}")
            print(f"  siglip2_vision_tokens[0,0,:5] = {siglip2_vision_tokens[0,0,:5]}")
            print(f"  Has NaN: {torch.isnan(siglip2_vision_tokens).any().item()}")
        print("siglip2_vision_tokens", siglip2_vision_tokens.shape, "siglip2_text_tokens", siglip2_text_tokens.shape, "siglip2_text_attention_mask", siglip2_text_attention_mask.shape)
        print("siglip2_vision_tokens [0,0,:]: ", siglip2_vision_tokens[0,0,:])
        print("siglip2_text_tokens [0,:,:]: ", siglip2_text_tokens[0,:,:])
        print("siglip2_text_attention_mask[0,:]: ", siglip2_text_attention_mask[0,:])
        exit()
        return (
            eagle_features,
            eagle_input["attention_mask"],
            raw_vit_embeds,
            siglip2_vision_tokens,
            siglip2_text_tokens,
            siglip2_text_attention_mask,
        )

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()

        (
            eagle_embeds,
            eagle_mask,
            raw_vit_embeds,
            siglip2_vision_tokens,
            siglip2_text_tokens,
            siglip2_text_attention_mask,
        ) = self.forward_eagle(vl_input)

        # YL (TODO HACK): to resolve DDP issue when tune_visual=True
        # Ensure all trainable parameters in vision_model are used in the forward pass for DDP compatibility
        if self.training and self.tune_visual:
            dummy_term = torch.tensor(
                0.0, device=eagle_embeds.device, dtype=eagle_embeds.dtype, requires_grad=True
            )
            for param in self.eagle_model.vision_model.parameters():
                if param.requires_grad:
                    dummy_term = dummy_term + 0.0 * param.sum()
            eagle_embeds = eagle_embeds + dummy_term

        return BatchFeature(
            data={
                "backbone_features": eagle_embeds,
                "backbone_attention_mask": eagle_mask,
                "raw_vit_embeds": raw_vit_embeds,
                "siglip2_vision_tokens": siglip2_vision_tokens,
                "siglip2_text_tokens": siglip2_text_tokens,
                "siglip2_text_attention_mask": siglip2_text_attention_mask,
            }
        )  # [B, T2, hidden_size]
