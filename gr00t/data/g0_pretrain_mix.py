"""
G0 pretrain dataset mixture (ported from Isaac-GR00T-AlinVLA `alinvla_mix_v4`).

This module is a self-contained replacement for the per-dataset LeRobotMixtureDataset
plumbing that lives in the FineAct training scripts. It defines:

  1. ``DATASET_MIXES`` — named dataset mixtures (mixture name → list of entries).
     Each entry is ``{"dataset_name", "mix_ratio", "embodiment_tag"}``.
     Mirrors AlinVLA's ``gr00t/configs/data/dataset_mix.py`` format, minus the
     entries the user wanted excluded (droid, galaxea_*, agibot_*, neural_*).
  2. ``MODALITY_SPECS`` — per-dataset modality_keys / action_indices, ported
     straight from AlinVLA's ``gr00t/configs/data/pt_data_config.py``. Keys are
     prefixed with ``video.``, ``state.``, ``action.`` to match FineAct's
     ``ModalityConfig`` convention.
  3. ``G0DataConfig`` — a duck-typed DataConfig (``modality_config()`` +
     ``transform()``) used by ``LeRobotSingleDataset``. State and action are
     normalized with ``min_max`` (matching AlinVLA's default fallback in
     ``state_action_processor.py``), except ``simulation_gr1`` which uses
     ``StateActionSinCosTransform`` for state per the user-supplied
     ``FourierGr1ArmsWaistFLAREDataConfig``.
  4. ``build_dataset_list`` — resolves a mixture name + dataset roots into a
     list of ``(LeRobotSingleDataset, weight)`` tuples to feed
     ``LeRobotMixtureDataset``. Handles ``simulation_gr1`` by fanning out to
     every ``gr1_unified.*`` subdir of the GR1 sim root with weight evenly
     split.

User decisions applied:
  - ``simulation_gr1``: expand into all ``gr1_unified.*`` subdirs, weight /N
  - ``EmbodimentTag.SIMULATION_GR1`` (doesn't exist in FineAct) → use
    ``EmbodimentTag.GR1`` instead
  - gr1_unified annotation key: use the dataset's actual key
    ``annotation.human.coarse_action`` (not AlinVLA's ``task_description``)
  - roboturk ``state.none``: keep AlinVLA spec verbatim (the key truly exists
    in the dataset's modality.json with start=0/end=7)
  - Weight scaling: max weight is scaled to 1.0 to satisfy
    ``LeRobotMixtureDataset``'s primary-dataset requirement
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from gr00t.data.dataset import LeRobotSingleDataset, ModalityConfig
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import (
    StateActionSinCosTransform,
    StateActionToTensor,
    StateActionTransform,
)
from gr00t.data.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)
from gr00t.model.transforms import GR00TTransform


# ---------------------------------------------------------------------------
# 1. Mixture registry — alinvla_mix_v4 minus droid/galaxea_*/agibot_*/neural_*
# ---------------------------------------------------------------------------

# NOTE: ``simulation_gr1`` uses EmbodimentTag.GR1 (FineAct has no SIMULATION_GR1).
DATASET_MIXES: Dict[str, List[Dict[str, Any]]] = {
    "g0_pretrain_v1": [
        {"dataset_name": "fractal20220817_data", "mix_ratio": 0.08, "embodiment_tag": EmbodimentTag.OXE_FRACTAL},
        {"dataset_name": "kuka", "mix_ratio": 0.08, "embodiment_tag": EmbodimentTag.OXE_KUKA},
        {"dataset_name": "bridge_orig", "mix_ratio": 0.08, "embodiment_tag": EmbodimentTag.OXE_BRIDGE_ORIG},
        {"dataset_name": "taco_play", "mix_ratio": 0.0168, "embodiment_tag": EmbodimentTag.OXE_TACO},
        {"dataset_name": "jaco_play", "mix_ratio": 0.003, "embodiment_tag": EmbodimentTag.OXE_JACO},
        {"dataset_name": "berkeley_cable_routing", "mix_ratio": 0.0016, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_CABLE_ROUTING},
        {"dataset_name": "roboturk", "mix_ratio": 0.013, "embodiment_tag": EmbodimentTag.OXE_ROBOTURK},
        {"dataset_name": "viola", "mix_ratio": 0.006, "embodiment_tag": EmbodimentTag.OXE_VIOLA},
        {"dataset_name": "berkeley_autolab_ur5", "mix_ratio": 0.006, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_AUTOLAB_UR5},
        {"dataset_name": "toto", "mix_ratio": 0.01, "embodiment_tag": EmbodimentTag.OXE_TOTO},
        {"dataset_name": "language_table", "mix_ratio": 0.025, "embodiment_tag": EmbodimentTag.OXE_LANGUAGE_TABLE},
        {"dataset_name": "stanford_hydra_dataset_converted_externally_to_rlds", "mix_ratio": 0.025, "embodiment_tag": EmbodimentTag.OXE_STANFORD_HYDRA},
        {"dataset_name": "austin_buds_dataset_converted_externally_to_rlds", "mix_ratio": 0.0012, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_BUDS},
        {"dataset_name": "nyu_franka_play_dataset_converted_externally_to_rlds", "mix_ratio": 0.004, "embodiment_tag": EmbodimentTag.OXE_NYU_FRANKA_PLAY},
        {"dataset_name": "furniture_bench_dataset_converted_externally_to_rlds", "mix_ratio": 0.014, "embodiment_tag": EmbodimentTag.OXE_FURNITURE_BENCH},
        {"dataset_name": "ucsd_kitchen_dataset_converted_externally_to_rlds", "mix_ratio": 0.0002, "embodiment_tag": EmbodimentTag.OXE_UCSD_KITCHEN},
        {"dataset_name": "austin_sailor_dataset_converted_externally_to_rlds", "mix_ratio": 0.012, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_SAILOR},
        {"dataset_name": "austin_sirius_dataset_converted_externally_to_rlds", "mix_ratio": 0.01, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_SIRIUS},
        {"dataset_name": "dlr_edan_shared_control_converted_externally_to_rlds", "mix_ratio": 0.0004, "embodiment_tag": EmbodimentTag.OXE_DLR_EDAN_SHARED_CONTROL},
        {"dataset_name": "iamlab_cmu_pickup_insert_converted_externally_to_rlds", "mix_ratio": 0.005, "embodiment_tag": EmbodimentTag.OXE_IAMLAB_CMU_PICKUP_INSERT},
        {"dataset_name": "utaustin_mutex", "mix_ratio": 0.012, "embodiment_tag": EmbodimentTag.OXE_UTAUSTIN_MUTEX},
        {"dataset_name": "berkeley_fanuc_manipulation", "mix_ratio": 0.004, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_FANUC_MANIPULATION},
        {"dataset_name": "cmu_stretch", "mix_ratio": 0.0008, "embodiment_tag": EmbodimentTag.OXE_CMU_STRETCH},
        {"dataset_name": "bc_z", "mix_ratio": 0.04, "embodiment_tag": EmbodimentTag.OXE_BC_Z},
        {"dataset_name": "fmb_dataset", "mix_ratio": 0.04, "embodiment_tag": EmbodimentTag.OXE_FMB_DATASET},
        {"dataset_name": "dobbe", "mix_ratio": 0.01, "embodiment_tag": EmbodimentTag.OXE_DOBBE},
        {"dataset_name": "humanoid_everyday_g1", "mix_ratio": 0.025, "embodiment_tag": EmbodimentTag.OXE_HUMANOID_EVERYDAY_G1},
        {"dataset_name": "humanoid_everyday_h1", "mix_ratio": 0.025, "embodiment_tag": EmbodimentTag.OXE_HUMANOID_EVERYDAY_H1},
        {"dataset_name": "action_net", "mix_ratio": 0.05, "embodiment_tag": EmbodimentTag.OXE_ACTION_NET},
        # simulation_gr1 fans out to N gr1_unified.* subdirs at build time;
        # GR1 sim datasets have no SIMULATION_GR1 tag in FineAct → reuse GR1.
        {"dataset_name": "simulation_gr1", "mix_ratio": 0.4, "embodiment_tag": EmbodimentTag.GR1},
    ],
}


# ---------------------------------------------------------------------------
# 2. Per-dataset modality spec — ported from AlinVLA pt_data_config.py
#    (only modality_keys / delta_indices; FineAct doesn't support
#    ActionConfig.rep/type/format from AlinVLA's ModalityConfig)
# ---------------------------------------------------------------------------

_EEF_STATE_3 = ["state.end_effector_position", "state.end_effector_rotation", "state.gripper_position"]
_EEF_ACTION_3 = ["action.end_effector_position", "action.end_effector_rotation", "action.gripper_close"]
_TASK_LANG = ["annotation.human.action.task_description"]

MODALITY_SPECS: Dict[str, Dict[str, Any]] = {
    # ---- EEF-style OXE datasets (state: eef_pos/rot/gripper_pos, action: eef_pos/rot/gripper_close) ----
    "fractal20220817_data": {
        "video_keys": ["video.primary"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "kuka": {
        "video_keys": ["video.primary"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "bridge_orig": {
        "video_keys": ["video.primary", "video.secondary"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "taco_play": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "jaco_play": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "berkeley_autolab_ur5": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "stanford_hydra_dataset_converted_externally_to_rlds": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "nyu_franka_play_dataset_converted_externally_to_rlds": {
        "video_keys": ["video.primary", "video.secondary"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "furniture_bench_dataset_converted_externally_to_rlds": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "austin_sailor_dataset_converted_externally_to_rlds": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "austin_sirius_dataset_converted_externally_to_rlds": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "dlr_edan_shared_control_converted_externally_to_rlds": {
        "video_keys": ["video.primary"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "cmu_stretch": {
        "video_keys": ["video.primary"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "bc_z": {
        "video_keys": ["video.primary"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "fmb_dataset": {
        "video_keys": ["video.primary", "video.secondary", "video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "dobbe": {
        "video_keys": ["video.wrist"],
        "state_keys": _EEF_STATE_3,
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    # ---- Joint-state OXE datasets (state: joint_position [+ gripper_pos]) ----
    "berkeley_cable_routing": {
        "video_keys": ["video.primary", "video.secondary", "video.wrist"],
        "state_keys": ["state.joint_position"],
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "viola": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": ["state.joint_position", "state.gripper_position"],
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "toto": {
        "video_keys": ["video.primary"],
        "state_keys": ["state.joint_position", "state.gripper_position"],
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "austin_buds_dataset_converted_externally_to_rlds": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": ["state.joint_position", "state.gripper_position"],
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "ucsd_kitchen_dataset_converted_externally_to_rlds": {
        "video_keys": ["video.primary"],
        "state_keys": ["state.joint_position"],
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "utaustin_mutex": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": ["state.joint_position", "state.gripper_position"],
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    "berkeley_fanuc_manipulation": {
        "video_keys": ["video.primary", "video.wrist"],
        "state_keys": ["state.joint_position", "state.gripper_position"],
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    # ---- Single key "none" state ----
    "roboturk": {
        "video_keys": ["video.primary"],
        "state_keys": ["state.none"],
        "action_keys": _EEF_ACTION_3,
        "language_keys": _TASK_LANG,
    },
    # ---- 2-DoF planar action ----
    "language_table": {
        "video_keys": ["video.primary"],
        "state_keys": ["state.end_effector_position"],
        "action_keys": ["action.end_effector_position"],
        "language_keys": _TASK_LANG,
    },
    # ---- Humanoid bimanual (g1 / h1) ----
    "humanoid_everyday_g1": {
        "video_keys": ["video.egocentric_resized"],
        "state_keys": [
            "state.left_arm", "state.left_hand", "state.right_arm", "state.right_hand",
        ],
        "action_keys": [
            "action.left_arm", "action.left_hand", "action.right_arm", "action.right_hand",
        ],
        "language_keys": _TASK_LANG,
    },
    "humanoid_everyday_h1": {
        "video_keys": ["video.egocentric_resized"],
        "state_keys": [
            "state.left_arm", "state.left_hand", "state.right_arm", "state.right_hand",
        ],
        "action_keys": [
            "action.left_arm", "action.left_hand", "action.right_arm", "action.right_hand",
        ],
        "language_keys": _TASK_LANG,
    },
    # ---- Bare flat state/action ----
    "action_net": {
        "video_keys": ["video.primary"],
        "state_keys": ["state.state"],
        "action_keys": ["action.action"],
        "language_keys": _TASK_LANG,
    },
    # ---- GR1 sim (matches FourierGr1ArmsWaistFLAREDataConfig: 5 keys, no legs/neck) ----
    # SinCos state transform is applied via the is_gr1_sim flag in get_data_config().
    # observation_indices is [0] (single-frame) like every other dataset in this mix;
    # the future-frame split is disabled both at the data side (n_timesteps==1 path in
    # collate) and the model side (need_future_backbone=False under the pretrain
    # sbatch). Annotation key matches what the gr1_unified.* modality.json exposes.
    "simulation_gr1": {
        "video_keys": ["video.ego_view"],
        "state_keys": [
            "state.left_arm", "state.right_arm",
            "state.left_hand", "state.right_hand",
            "state.waist",
        ],
        "action_keys": [
            "action.left_arm", "action.right_arm",
            "action.left_hand", "action.right_hand",
            "action.waist",
        ],
        "language_keys": ["annotation.human.coarse_action"],
    },
}


# ---------------------------------------------------------------------------
# 3. DataConfig builder — AlinVLA normalization scheme
# ---------------------------------------------------------------------------
#
# AlinVLA pretrain (see gr00t/data/state_action/state_action_processor.py
# apply_state lines 222-230, apply_action lines 365-378) falls back to
# min_max normalization for every state/action key unless the modality config
# explicitly lists the key under ``sin_cos_embedding_keys`` (state only) or
# ``mean_std_embedding_keys`` (state or action). None of the 30 datasets in
# alinvla_mix_v4 use those fields, so every state and action key gets min_max.
#
# Special case: ``simulation_gr1`` is configured per the user-supplied
# ``FourierGr1ArmsWaistFLAREDataConfig`` — state uses ``StateActionSinCosTransform``
# (sin/cos encoding of joint angles, no normalization parameters), action uses
# min_max. ``observation_indices`` is ``[0, 15]`` instead of ``[0]`` for that
# config (two-step state history).


@dataclass
class G0DataConfig:
    """Duck-typed FineAct DataConfig built from a MODALITY_SPECS entry.

    Implements ``modality_config()`` and ``transform()`` so the result can be
    passed straight to ``LeRobotSingleDataset`` like any ``BaseDataConfig``.

    ``is_gr1_sim`` switches the state pathway to ``StateActionSinCosTransform``
    (matching FourierGr1ArmsWaistFLAREDataConfig); everything else uses
    AlinVLA's default ``min_max`` for both state and action.
    """

    video_keys: List[str]
    state_keys: List[str]
    action_keys: List[str]
    language_keys: List[str]
    observation_indices: List[int] = field(default_factory=lambda: [0])
    action_indices: List[int] = field(default_factory=lambda: list(range(16)))
    max_state_dim: int = 64
    max_action_dim: int = 64
    video_height: int = 224
    video_width: int = 224
    is_gr1_sim: bool = False

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        # State transform: sin/cos for GR1 sim, min_max for everything else.
        if self.is_gr1_sim:
            state_block = [
                StateActionToTensor(apply_to=self.state_keys),
                StateActionSinCosTransform(apply_to=self.state_keys),
            ]
        else:
            state_block = [
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={k: "min_max" for k in self.state_keys},
                ),
            ]

        # Action transform: min_max for all keys (matches AlinVLA default).
        action_block = [
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={k: "min_max" for k in self.action_keys},
            ),
        ]

        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(
                apply_to=self.video_keys,
                height=self.video_height,
                width=self.video_width,
                interpolation="linear",
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            *state_block,
            *action_block,
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=self.max_state_dim,
                max_action_dim=self.max_action_dim,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)


def _select_primary_video_key(video_keys: List[str]) -> List[str]:
    """Pick a single video key per dataset to keep VLM inputs uniform.

    Rule: drop wrist-style keys, take the first remaining. If every key looks
    wrist-like (e.g. dobbe with only ``video.wrist``), fall back to the first
    key in the list. This collapses multi-camera datasets to one image so the
    transform stack (which concats views via torch.cat) and the VLM input
    (one ``<image>`` per sample) are homogeneous across the mixture.
    """
    non_wrist = [k for k in video_keys if "wrist" not in k.lower()]
    primary = non_wrist[0] if non_wrist else video_keys[0]
    return [primary]


def get_data_config(
    dataset_name: str,
    action_horizon: int = 16,
    video_height: int = 224,
    video_width: int = 224,
    max_state_dim: int = 64,
    max_action_dim: int = 64,
) -> G0DataConfig:
    spec = MODALITY_SPECS[dataset_name]
    # All datasets in this mixture use observation_indices=[0] (single current frame).
    # The model's input_2/future-backbone path is gated by --vision-token-num and
    # --qformer-input-time on the script side; the pretrain sbatch leaves both at the
    # "no future" setting, so eagle2_* is not consumed and collate skips the eagle1/
    # eagle2 split when n_timesteps == 1 (see gr00t/model/transforms.py).
    is_gr1_sim = dataset_name == "simulation_gr1"
    return G0DataConfig(
        video_keys=_select_primary_video_key(spec["video_keys"]),
        state_keys=spec["state_keys"],
        action_keys=spec["action_keys"],
        language_keys=spec["language_keys"],
        observation_indices=[0],
        action_indices=list(range(action_horizon)),
        video_height=video_height,
        video_width=video_width,
        max_state_dim=max_state_dim,
        max_action_dim=max_action_dim,
        is_gr1_sim=is_gr1_sim,
    )


# ---------------------------------------------------------------------------
# 4. Path resolution + dataset builder
# ---------------------------------------------------------------------------


def _resolve_paths(
    dataset_name: str,
    openx_root: str,
    gr1_sim_root: str,
) -> List[str]:
    """Resolve a logical dataset_name to one or more concrete dataset paths."""
    if dataset_name == "simulation_gr1":
        pattern = os.path.join(gr1_sim_root, "gr1_unified.*")
        subdirs = sorted(p for p in glob.glob(pattern) if os.path.isdir(p))
        if not subdirs:
            raise FileNotFoundError(
                f"No gr1_unified.* subdirs under {gr1_sim_root} for simulation_gr1"
            )
        return subdirs
    path = os.path.join(openx_root, dataset_name)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Dataset path {path} does not exist (for {dataset_name!r})")
    return [path]


def build_dataset_list(
    mix_name: str,
    openx_root: str,
    gr1_sim_root: str,
    video_backend: str = "decord",
    action_horizon: int = 16,
    video_height: int = 224,
    video_width: int = 224,
    max_state_dim: int = 64,
    max_action_dim: int = 64,
) -> List[Tuple[LeRobotSingleDataset, float]]:
    """Build a ``[(LeRobotSingleDataset, weight), ...]`` list ready for ``LeRobotMixtureDataset``.

    Weights are scaled so the maximum becomes 1.0 — ``LeRobotMixtureDataset``
    requires at least one ``weight == 1.0`` (its "primary dataset" check).
    Relative ratios between datasets are preserved.
    """
    if mix_name not in DATASET_MIXES:
        raise KeyError(f"Unknown dataset_mix {mix_name!r}; available: {list(DATASET_MIXES)}")

    expanded: List[Tuple[str, str, float, EmbodimentTag]] = []  # (path, dataset_name, weight, tag)
    for entry in DATASET_MIXES[mix_name]:
        name = entry["dataset_name"]
        base_weight = float(entry["mix_ratio"])
        tag = entry["embodiment_tag"]
        paths = _resolve_paths(name, openx_root, gr1_sim_root)
        per_path_weight = base_weight / len(paths)
        for p in paths:
            expanded.append((p, name, per_path_weight, tag))

    # Scale so max weight == 1.0 (LeRobotMixtureDataset requirement)
    max_w = max(w for _, _, w, _ in expanded)
    if max_w <= 0:
        raise ValueError("All mixture weights are <= 0")
    scale = 1.0 / max_w

    out: List[Tuple[LeRobotSingleDataset, float]] = []
    print(
        f"[g0_pretrain_mix] Building mixture '{mix_name}' "
        f"({len(expanded)} concrete datasets, weight scale = {scale:.4f})"
    )
    for path, name, w, tag in expanded:
        dc = get_data_config(
            name,
            action_horizon=action_horizon,
            video_height=video_height,
            video_width=video_width,
            max_state_dim=max_state_dim,
            max_action_dim=max_action_dim,
        )
        # Force the nearest-neighbor PyAV branch for this mix only. The legacy
        # ``torchvision_av`` branch in gr00t/utils/video.py requires exact float
        # equality between the parquet-stored timestamps and the PyAV-computed
        # frame pts, which breaks on OXE-LeRobot mp4s (float32->float64
        # promotion + stream-start-time quirks). ``torchvision_av_nearest`` is
        # behavior-identical to ``torchvision_av`` when the exact match would
        # have succeeded, but recovers gracefully when it would not. Restricted
        # to this mix so existing torchvision_av/decord users are unaffected.
        mix_video_backend = (
            "torchvision_av_nearest" if video_backend == "torchvision_av" else video_backend
        )
        ds = LeRobotSingleDataset(
            dataset_path=path,
            modality_configs=dc.modality_config(),
            embodiment_tag=tag,
            video_backend=mix_video_backend,
            transforms=dc.transform(),
        )
        scaled_w = w * scale
        out.append((ds, scaled_w))
        print(f"  [{tag.value:>50s}] w={scaled_w:.4f}  {path}")
    return out


# ---------------------------------------------------------------------------
# 5. Per-embodiment discrete head spec (mix-only path)
# ---------------------------------------------------------------------------


def _read_action_spec_from_modality_json(
    modality_path: str, action_keys_with_prefix: List[str]
) -> Dict[str, Any]:
    """Parse a dataset's meta/modality.json and produce the per-embodiment spec.

    Returns dict with keys: action_dim, discrete_indices, per_step_min, per_step_max.

    The action_keys_with_prefix list (e.g. ["action.end_effector_position",
    "action.gripper_close"]) is matched against modality.json's top-level "action"
    dict (whose keys are bare, e.g. "end_effector_position"). Indices in the
    output are RE-MAPPED to a contiguous [0..action_dim) range matching the order
    of the modality.json fields (sorted by their original ``start`` offset). This
    matches what FineAct's ``ConcatTransform`` produces at runtime.
    """
    import json

    with open(modality_path, "r") as f:
        modality = json.load(f)
    action_modality = modality.get("action", {})

    requested = {k.replace("action.", "", 1) for k in action_keys_with_prefix}
    filtered = {k: v for k, v in action_modality.items() if k in requested}
    if not filtered:
        raise ValueError(
            f"No action keys matched in {modality_path}. "
            f"Requested {sorted(requested)}, available {sorted(action_modality)}."
        )

    # Sort by original start offset so the re-mapping mirrors data layout.
    sorted_items = sorted(filtered.items(), key=lambda kv: kv[1].get("start", 0))

    action_dim = 0
    discrete_indices: List[int] = []
    per_step_min: List[float] = []
    per_step_max: List[float] = []
    for key, info in sorted_items:
        start = int(info["start"])
        end = int(info["end"])
        dim_len = end - start
        dtype = info.get("dtype")
        range_vals = info.get("range")
        is_discrete = dtype == "int64"

        if range_vals is not None and len(range_vals) >= 2:
            lo, hi = float(range_vals[0]), float(range_vals[1])
        else:
            lo, hi = -1.0, 1.0

        for _ in range(dim_len):
            if is_discrete:
                discrete_indices.append(action_dim)
            per_step_min.append(lo)
            per_step_max.append(hi)
            action_dim += 1

    return {
        "action_dim": action_dim,
        "discrete_indices": discrete_indices,
        "per_step_min": per_step_min,
        "per_step_max": per_step_max,
    }


def build_per_embodiment_discrete_specs(
    mix_name: str,
    openx_root: str,
    gr1_sim_root: str,
) -> Dict[int, Dict[str, Any]]:
    """Build {embodiment_id (int) -> spec dict} for every unique tag in the mixture.

    The integer id is the projector index from
    ``gr00t.data.embodiment_tags.EMBODIMENT_TAG_MAPPING[tag.value]`` — same id the
    model receives in ``inputs["embodiment_id"]``. ``simulation_gr1`` resolves to
    multiple paths but uses one shared tag (GR1), so we only inspect the first
    path's modality.json.
    """
    from gr00t.data.embodiment_tags import EMBODIMENT_TAG_MAPPING

    if mix_name not in DATASET_MIXES:
        raise KeyError(f"Unknown dataset_mix {mix_name!r}; available: {list(DATASET_MIXES)}")

    specs: Dict[int, Dict[str, Any]] = {}
    for entry in DATASET_MIXES[mix_name]:
        tag = entry["embodiment_tag"]
        emb_id = int(EMBODIMENT_TAG_MAPPING[tag.value])
        if emb_id in specs:
            continue  # already processed (e.g., another sub-dir sharing the tag)

        name = entry["dataset_name"]
        paths = _resolve_paths(name, openx_root, gr1_sim_root)
        modality_path = os.path.join(paths[0], "meta", "modality.json")
        if not os.path.isfile(modality_path):
            raise FileNotFoundError(
                f"Cannot derive per-embodiment spec for {name!r}: "
                f"missing {modality_path}"
            )

        action_keys = MODALITY_SPECS[name]["action_keys"]
        spec = _read_action_spec_from_modality_json(modality_path, action_keys)
        specs[emb_id] = spec
        print(
            f"[per-emb spec] {tag.value:>50s} (id={emb_id:>2d}): "
            f"action_dim={spec['action_dim']}, "
            f"discrete_indices={spec['discrete_indices']}"
        )
    return specs
