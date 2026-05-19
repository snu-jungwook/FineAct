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
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional

import torch
import tyro
from transformers import TrainingArguments

from gr00t.data.dataset import LeRobotMixtureDataset, LeRobotSingleDataset
from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.experiment.runner import TrainRunner
from gr00t.model.transforms import EMBODIMENT_TAG_MAPPING
from gr00t.utils.peft import get_lora_model


@dataclass
class ArgsConfig:
    """Configuration for GR00T model fine-tuning."""

    # Dataset parameters
    dataset_path: List[str] = field(default_factory=list)
    """Path to the dataset directory or directories. Optional when --dataset-mix is provided."""

    dataset_mix: Optional[str] = None
    """Named pretrain mixture from gr00t.data.g0_pretrain_mix.DATASET_MIXES (e.g. 'g0_pretrain_v1').
    If set, overrides --dataset-path / --data-config / --embodiment-tag — each dataset in the
    mixture gets its own per-tag modality config and embodiment tag."""

    pt_openx_root: str = "/data/shared_dataset/g0_pretrain_dataset/openx_lerobot"
    """Root directory containing OXE LeRobot subdirs (used only with --dataset-mix)."""

    pt_gr1_sim_root: str = "/data/shared_dataset/GR00T-X-Embodiment-Sim"
    """Root directory containing gr1_unified.* subdirs (used only with --dataset-mix)."""

    output_dir: str = "/tmp/gr00t"
    """Directory to save model checkpoints."""

    data_config: Literal[tuple(DATA_CONFIG_MAP.keys())] = "fourier_gr1_arms_only"
    """Data configuration name from DATA_CONFIG_MAP, we assume all datasets have the same data config"""

    # Training parameters
    batch_size: int = 32
    """Batch size per GPU for training."""

    max_steps: int = 10000
    """Maximum number of training steps."""

    num_gpus: int = 1
    """Number of GPUs to use for training."""

    save_steps: int = 1000
    """Number of steps between saving checkpoints."""

    # Model parameters
    base_model_path: str = "nvidia/GR00T-N1.5-3B"
    """Path or HuggingFace model ID for the base model."""

    action_horizon: int = 16
    """Action horizon for model/action-head config."""

    action_dim: int = 32
    """Action dimension for model/action-head config."""

    max_num_embodiments: int = 32
    """Number of embodiment slots in the action head's per-embodiment projectors
    (state_encoder / action_encoder / action_decoder). Must be > max embodiment_id
    seen at training time. Default 32 matches upstream; bump (e.g. 64) when a
    mixture (g0_pretrain_v1) includes embodiment_ids ≥ 32 (humanoid_everyday_g1=32,
    humanoid_everyday_h1=33, action_net=34, neural_gr1=35)."""

    ddp_find_unused_parameters: bool = False
    """Pass-through to TrainingArguments. Set True only when forward leaves some
    parameters un-touched per step — e.g. stage1 with --dataset-mix uses
    per-embodiment-slot CategorySpecificLinear, so each batch only touches a
    subset of slots. Off by default to avoid the DDP unused-param tracking
    overhead."""

    tune_llm: bool = False
    """Whether to fine-tune the language model backbone."""

    tune_visual: bool = False
    """Whether to fine-tune the vision tower."""

    tune_projector: bool = True
    """Whether to fine-tune the projector."""

    tune_diffusion_model: bool = True
    """Whether to fine-tune the diffusion model."""

    resume: bool = False
    """Whether to resume from a checkpoint."""

    # Advanced training parameters
    learning_rate: float = 1e-4
    """Learning rate for training."""

    weight_decay: float = 1e-5
    """Weight decay for AdamW optimizer."""

    warmup_ratio: float = 0.05
    """Ratio of total training steps used for warmup."""

    lora_rank: int = 0
    """Rank for the LORA model. If 0, no LORA will be used."""

    lora_alpha: int = 16
    """Alpha value for the LORA model."""

    lora_dropout: float = 0.1
    """Dropout rate for the LORA model."""

    lora_full_model: bool = False
    """Whether to use the full model for LORA. If False, only the action head will be trained."""

    dataloader_num_workers: int = 24
    """Number of workers for data loading."""

    report_to: Literal["wandb", "tensorboard", "azure_ml"] = "wandb"
    """Where to report training metrics (e.g., 'wandb', 'tensorboard', 'azure_ml')."""

    seed: int = 42
    """Random seed used for the dataset mixer and TrainingArguments (controls shuffling, init, etc.)."""

    # Data loading parameters
    embodiment_tag: Literal[tuple(EMBODIMENT_TAG_MAPPING.keys())] = "new_embodiment"
    """Embodiment tag to use for training. e.g. 'new_embodiment', 'gr1'"""

    video_backend: Literal["decord", "torchvision_av", "opencv"] = "torchvision_av"
    """Video backend to use for training. [decord, torchvision_av]"""

    # Mixture dataset parameters
    balance_dataset_weights: bool = True
    """Used in LeRobotMixtureDataset. If True, we will balance the dataset weights, by multiplying the total trajectory to each dataset"""

    # Mixture dataset parameters
    balance_trajectory_weights: bool = True
    """Used in LeRobotMixtureDataset. If True, sample trajectories within a dataset weighted by their length; otherwise, equal weighting."""

    run_name: str = None
    """Name of the run. If None, will be set to the current date and time."""

    load_action_head: bool = True
    """Whether to load the action head. If False, the action head will be randomly initialized"""

    keep_pretrained_action_head_when_no_load: bool = False
    """Only used when load_action_head=False. If True, keep pretrained action head weights when compatible and initialize only mismatched/new params."""

    debug_pretrained_loading: bool = False
    """Print missing/unexpected/mismatched key summary after from_pretrained."""

    vision_token_num: int = 32
    """Number of vision tokens to use for training."""

    flare_loss_lambda: float = 1.0
    """Lambda for the flare loss."""

    flare_align_layers: int = 12
    """Layer number from DiT layers to align (Max 16)."""

    image_count: int = 1
    """Number of images to use for training."""

    video_only: bool = False
    """Whether to only use video for training."""

    # QFormer parameters
    use_qformer: bool = True
    """Whether to use QFormer for reasoning."""

    qformer_loss_lambda: float = 0.2
    """Lambda for the QFormer loss."""

    num_qformer_queries: int = 64
    """Number of QFormer query tokens."""

    num_reasoning_tokens: int = 64
    """Number of reasoning tokens (DiT input, 0 in stage1)."""

    qformer_align_layers: int = 12
    """Layer number from DiT layers to align for QFormer (Max 16)."""

    qformer_num_layers: int = 4
    """Number of QFormer layers."""

    qformer_num_heads: int = 8
    """Number of attention heads in QFormer."""

    qformer_dropout: float = 0.0
    """Dropout rate in QFormer."""

    qformer_mlp_ratio: float = 4.0
    """MLP expansion ratio in QFormer."""

    # Two-stage training parameters
    training_stage: Literal["stage1", "stage2", "eval"] = "stage2"
    """Training stage: 'stage1' (train QFormer+DiT together with action loss only) or 'stage2' (train DiT, optionally freeze QFormer, with all losses)"""

    stage1_load_qformer_weights: bool = False
    """Whether to load QFormer weights when doing Stage1 training. If False, QFormer will be randomly initialized."""

    qformer_checkpoint_path: str = None
    """Path to Stage1 checkpoint for loading QFormer weights in Stage2 (e.g., checkpoints/stage1/checkpoint-30000)"""

    freeze_qformer_stage2: bool = False
    """Whether to freeze QFormer in stage2 (if False, fine-tune QFormer with DiT)"""
    
    # Time configuration for inputs
    qformer_input_time: Literal["current", "future"] = "current"
    """Input time for Q-former: 'current' (use backbone_output) or 'future' (use future_backbone_output)"""
    
    flare_input_time: Literal["current", "future"] = "future"
    """Input time for FLARE: 'future' (use future_backbone_output) or 'current' (use backbone_output)"""

    # ============================================================================ #
    # SigLIP2 path for QFormer input
    # ============================================================================ #
    use_siglip_for_qformer: bool = False
    """If True, replace the VLM-derived QFormer input with a SigLIP2-large-patch16-256
    encoder + 4-layer self-attention fusion (256 vision + 32 text → 288 tokens) feeding
    QFormer cross-attention. Stage2 still uses the GR00T VLM backbone for DiT cross-attn
    context. SigLIP is frozen in both stages; in stage2 the QFormer + VL fusion are also
    frozen when --freeze-qformer-stage2 is set."""

    qformer_use_siglip_vl_fusion: bool = True
    """Whether to project SigLIP vision+text tokens and fuse them with a self-attention
    transformer before QFormer cross-attention (used only when --use-siglip-for-qformer)."""

    qformer_vl_fusion_num_layers: int = 4
    """Number of self-attention layers in the SigLIP→QFormer fusion transformer."""

    qformer_vl_fusion_num_heads: int = 8
    """Heads in the SigLIP→QFormer fusion transformer."""

    qformer_vl_fusion_head_dim: int = 128
    """Per-head dim in the SigLIP→QFormer fusion transformer (must satisfy heads*head_dim==hidden_dim)."""

    qformer_vl_fusion_dropout: float = 0.0
    """Dropout in the SigLIP→QFormer fusion transformer."""

    qformer_hidden_dim: int = 1024
    """Hidden dim for QFormer queries and VL fusion. Matches SigLIP2-large hidden=1024."""

    qformer_vision_embed_dim: int = 1024
    """SigLIP2 vision token embedding dim."""

    qformer_text_embed_dim: int = 1024
    """SigLIP2 text token embedding dim."""

    siglip2_images_per_batch: int = 3
    """Number of images per batch used by the SigLIP path (multi-view) when fusing."""

    tune_siglip_stage1: bool = False
    """If True (and --use-siglip-for-qformer and --training-stage stage1), the SigLIP
    vision and text encoders are jointly trained with QFormer + DiT in stage1. Stage2
    always keeps SigLIP frozen regardless. Default False preserves the previous
    behavior (SigLIP frozen in both stages)."""

    dit_cross_attention_dim: Optional[int] = None
    """If set (int), overrides DiT cross-attention K/V dim AND backbone_embedding_dim
    (both feed DiT cross-attn and are kept in sync). Use this in stage1 with
    --qformer-hidden-dim=N to run an all-N-dim SigLIP→QFormer→DiT pipeline with
    qformer_to_dit_proj as Identity (no projection). Leave unset in stage2 to keep
    GR00T-N1.5-3B's pretrained DiT (cross_attention_dim=2048). Only applies when
    --no-load-action-head is set (action head is re-constructed from cfg)."""

    enable_queued_config_override: bool = False
    """If True, apply in-code config overrides (useful for long SLURM queue waits)."""

    config_override_profile: Literal["none", "franka_default"] = "none"
    """Override profile key used when enable_queued_config_override=True."""


def apply_queued_config_overrides(config: ArgsConfig) -> ArgsConfig:
    if not config.enable_queued_config_override:
        return config

    override_profiles = {
        "none": {},
        "franka_default": {
            "data_config": "real_franka_joint",
            "max_steps": 60000,
            "save_steps": 10000,
            "batch_size": 32,
            "learning_rate": 1e-4,
        },
    }

    overrides = override_profiles[config.config_override_profile]
    if not overrides:
        print(
            f"[QUEUE_CONFIG_OVERRIDE] profile='{config.config_override_profile}' has no changes."
        )
        return config

    print(f"[QUEUE_CONFIG_OVERRIDE] Applying profile='{config.config_override_profile}'")
    for key, new_value in overrides.items():
        old_value = getattr(config, key)
        setattr(config, key, new_value)
        print(f"[QUEUE_CONFIG_OVERRIDE] {key}: {old_value} -> {new_value}")
    return config


#####################################################################################
# main training function
#####################################################################################


def main(config: ArgsConfig):
    """Main training function."""
    # ------------ step 1: load dataset ------------
    embodiment_tag = EmbodimentTag(config.embodiment_tag)

    # 1.1 modality configs and transforms
    data_config_cls = DATA_CONFIG_MAP[config.data_config]
    modality_configs = data_config_cls.modality_config()
    transforms = data_config_cls.transform()

    # 1.2 data loader: dataset_mix > multi-path > single-path
    if config.dataset_mix is None and len(config.dataset_path) == 0:
        raise ValueError(
            "Must specify either --dataset-mix or --dataset-path (no dataset source provided)"
        )
    if config.dataset_mix is not None:
        from gr00t.data.g0_pretrain_mix import build_dataset_list

        data_mixture = build_dataset_list(
            mix_name=config.dataset_mix,
            openx_root=config.pt_openx_root,
            gr1_sim_root=config.pt_gr1_sim_root,
            video_backend=config.video_backend,
            action_horizon=config.action_horizon,
        )
        train_dataset = LeRobotMixtureDataset(
            data_mixture=data_mixture,
            mode="train",
            balance_dataset_weights=config.balance_dataset_weights,
            balance_trajectory_weights=config.balance_trajectory_weights,
            seed=config.seed,
            metadata_config={"percentile_mixing_method": "weighted_average"},
        )
        print(f"[MIX] Loaded {len(data_mixture)} datasets via --dataset-mix={config.dataset_mix}")
    elif len(config.dataset_path) == 1:
        train_dataset = LeRobotSingleDataset(
            dataset_path=config.dataset_path[0],
            modality_configs=modality_configs,
            transforms=transforms,
            embodiment_tag=embodiment_tag,  # This will override the dataset's embodiment tag to "new_embodiment"
            video_backend=config.video_backend,
        )
    else:
        single_datasets = []
        for p in config.dataset_path:
            assert os.path.exists(p), f"Dataset path {p} does not exist"
            ## We use the same transforms, modality configs, and embodiment tag for all datasets here,
            ## in reality, you can use dataset from different modalities and embodiment tags
            dataset = LeRobotSingleDataset(
                dataset_path=p,
                modality_configs=modality_configs,
                transforms=transforms,
                embodiment_tag=embodiment_tag,
                video_backend=config.video_backend,
            )
            single_datasets.append(dataset)

        train_dataset = LeRobotMixtureDataset(
            data_mixture=[
                (dataset, 1.0)  # we will use equal weights for all datasets
                for dataset in single_datasets
            ],
            mode="train",
            balance_dataset_weights=config.balance_dataset_weights,
            balance_trajectory_weights=config.balance_trajectory_weights,
            seed=config.seed,
            metadata_config={
                "percentile_mixing_method": "weighted_average",
            },
        )
        print(f"Loaded {len(single_datasets)} datasets, with {config.dataset_path} ")

    # ------------ step 2: load model ------------
    if config.use_siglip_for_qformer:
        from gr00t.model_FINEACT.gr00t_n1_flare_siglip_qformer_action_dit import GR00T_N1_5
        print(f"[MODEL] Using SigLIP path: gr00t.model_FINEACT.gr00t_n1_flare_siglip_qformer_action_dit")
    else:
        from gr00t.model.gr00t_n1_flare_qformer_action_dit import GR00T_N1_5
        print(f"[MODEL] Using VLM path: gr00t.model.gr00t_n1_flare_qformer_action_dit")

    from_pretrained_kwargs = dict(
        pretrained_model_name_or_path=config.base_model_path,
        action_horizon=config.action_horizon,
        action_dim=config.action_dim,
        tune_llm=config.tune_llm,  # backbone's LLM
        tune_visual=config.tune_visual,  # backbone's vision tower
        tune_projector=config.tune_projector,  # action head's projector
        tune_diffusion_model=config.tune_diffusion_model,  # action head's DiT
        load_action_head=config.load_action_head,
        keep_pretrained_action_head_when_no_load=config.keep_pretrained_action_head_when_no_load,
        debug_pretrained_loading=config.debug_pretrained_loading,
        vision_token_num=config.vision_token_num,
        flare_loss_lambda=config.flare_loss_lambda,
        flare_align_layers=config.flare_align_layers,
        image_count=config.image_count,
        resume=config.resume,
        video_only=config.video_only,
        # QFormer parameters
        use_qformer=config.use_qformer,
        qformer_loss_lambda=config.qformer_loss_lambda,
        num_qformer_queries=config.num_qformer_queries,
        num_reasoning_tokens=config.num_reasoning_tokens,
        qformer_align_layers=config.qformer_align_layers,
        qformer_num_layers=config.qformer_num_layers,
        qformer_num_heads=config.qformer_num_heads,
        qformer_dropout=config.qformer_dropout,
        qformer_mlp_ratio=config.qformer_mlp_ratio,
        # Two-stage training parameters
        training_stage=config.training_stage,
        stage1_load_qformer_weights=config.stage1_load_qformer_weights,
        qformer_checkpoint_path=config.qformer_checkpoint_path,
        freeze_qformer_stage2=config.freeze_qformer_stage2,
        # Time configuration for inputs
        qformer_input_time=config.qformer_input_time,
        flare_input_time=config.flare_input_time,
        max_num_embodiments=config.max_num_embodiments,
    )

    if config.use_siglip_for_qformer:
        from_pretrained_kwargs.update(
            qformer_use_siglip_vl_fusion=config.qformer_use_siglip_vl_fusion,
            qformer_vl_fusion_num_layers=config.qformer_vl_fusion_num_layers,
            qformer_vl_fusion_num_heads=config.qformer_vl_fusion_num_heads,
            qformer_vl_fusion_head_dim=config.qformer_vl_fusion_head_dim,
            qformer_vl_fusion_dropout=config.qformer_vl_fusion_dropout,
            qformer_hidden_dim=config.qformer_hidden_dim,
            qformer_vision_embed_dim=config.qformer_vision_embed_dim,
            qformer_text_embed_dim=config.qformer_text_embed_dim,
            siglip2_images_per_batch=config.siglip2_images_per_batch,
            tune_siglip_stage1=config.tune_siglip_stage1,
            dit_cross_attention_dim=config.dit_cross_attention_dim,
        )

    model = GR00T_N1_5.from_pretrained(**from_pretrained_kwargs)

    # Set the model's compute_dtype to bfloat16
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"

    if config.lora_rank > 0:
        model = get_lora_model(
            model,
            rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            action_head_only=not config.lora_full_model,
        )

    # 2.1 modify training args
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        run_name=config.run_name,
        remove_unused_columns=False,
        deepspeed="",
        gradient_checkpointing=False,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=1,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_pin_memory=False,
        dataloader_persistent_workers=config.dataloader_num_workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=10.0,
        num_train_epochs=300,
        max_steps=config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        # evaluation_strategy="no",
        save_total_limit=10,
        report_to=config.report_to,
        seed=config.seed,
        do_eval=False,
        ddp_find_unused_parameters=config.ddp_find_unused_parameters,
        ddp_bucket_cap_mb=100,
        torch_compile_mode=None,
    )

    # 2.2 run experiment
    experiment = TrainRunner(
        train_dataset=train_dataset,
        model=model,
        training_args=training_args,
        resume_from_checkpoint=config.resume,
    )

    # 2.3 run experiment
    experiment.train()


if __name__ == "__main__":
    # Parse arguments using tyro
    config = tyro.cli(ArgsConfig)
    config = apply_queued_config_overrides(config)

    # Print the tyro config
    print("\n" + "=" * 50)
    print("GR00T FINE-TUNING CONFIGURATION:")
    print("=" * 50)
    for key, value in vars(config).items():
        print(f"{key}: {value}")
    print("=" * 50 + "\n")

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

    # Validate GPU configuration
    assert (
        config.num_gpus <= available_gpus
    ), f"Number of GPUs requested ({config.num_gpus}) is greater than the available GPUs ({available_gpus})"
    assert config.num_gpus > 0, "Number of GPUs must be greater than 0"
    print(f"Using {config.num_gpus} GPUs")

    if config.num_gpus == 1:
        # Single GPU mode - set CUDA_VISIBLE_DEVICES=0
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        # Run the script normally
        main(config)
    else:
        if os.environ.get("IS_TORCHRUN", "0") == "1":
            main(config)
        else:
            # Multi-GPU mode - use torchrun
            script_path = Path(__file__).absolute()
            # Remove any existing CUDA_VISIBLE_DEVICES from environment
            if "CUDA_VISIBLE_DEVICES" in os.environ:
                del os.environ["CUDA_VISIBLE_DEVICES"]

            # Use subprocess.run instead of os.system
            cmd = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={config.num_gpus}",
                "--nnodes=1",  # default to 1 node for now
                str(script_path),
            ]

            # Convert config to command line arguments
            for key, value in vars(config).items():
                if isinstance(value, bool):
                    # For boolean values, use --flag or --no-flag format
                    if value:
                        cmd.append(f"--{key.replace('_', '-')}")
                    else:
                        cmd.append(f"--no-{key.replace('_', '-')}")
                else:
                    # For non-boolean values, use --key value format
                    cmd.append(f"--{key.replace('_', '-')}")

                    # if the value is a list (e.g. dataset_path), we need to add each element in the list
                    if isinstance(value, list):
                        for v in value:
                            cmd.append(str(v))
                    else:
                        cmd.append(str(value))
            print("Running torchrun command: ", cmd)
            env = os.environ.copy()
            env["IS_TORCHRUN"] = "1"
            sys.exit(subprocess.run(cmd, env=env).returncode)
