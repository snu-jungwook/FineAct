import contextlib
import os
import pathlib
import re
import sys
from typing import Any
from types import SimpleNamespace

import numpy as np
import sentencepiece
import torch
import gr00t
from torch import nn
from transformers import AutoTokenizer
from transformers.feature_extraction_utils import BatchFeature


class OpenPiPI05Backbone(nn.Module):
    """Backbone adapter that returns prefix last hidden states from OpenPI Pi05."""

    def __init__(
        self,
        tune_llm: bool = False,
        tune_visual: bool = False,
        project_to_dim: int = 1536,
        openpi_src_path: str = "/sjw_alinlab1/home/jungwook/openpi/src",
        openpi_checkpoint_path: str | None = None,
        eagle_tokenizer_path: str | None = None,
        paligemma_tokenizer_path: str | None = None,
        max_token_len: int = 180,
        paligemma_variant: str = "gemma_2b",
        action_expert_variant: str = "gemma_300m",
        precision: str = "bfloat16",
        freeze_openpi: bool = True,
        **_: Any,
    ):
        super().__init__()
        self.project_to_dim = project_to_dim
        self.tune_llm = tune_llm
        self.tune_visual = tune_visual
        self._freeze_openpi = freeze_openpi
        self._max_token_len = int(max_token_len)
        self._shape_debug_printed = False
        self._debug_param_printed = False

        default_eagle_path = pathlib.Path(gr00t.__file__).resolve().parent / "model" / "backbone" / "eagle2_hg_model"
        self._eagle_tokenizer = AutoTokenizer.from_pretrained(
            str(eagle_tokenizer_path or default_eagle_path),
            trust_remote_code=True,
            use_fast=True,
        )

        src_path = pathlib.Path(openpi_src_path).expanduser().resolve()
        if str(src_path) not in sys.path:
            sys.path.insert(0, str(src_path))

        from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel

        spm_path = self._resolve_paligemma_tokenizer_path(paligemma_tokenizer_path)
        with spm_path.open("rb") as f:
            self._pi_tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

        paligemma_config = self._build_gemma_config(paligemma_variant)
        action_expert_config = self._build_gemma_config(action_expert_variant)
        self.pi_model = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True],
            precision=precision,
        )

        # NOTE: OpenPI weights are intentionally loaded via GR00T.from_pretrained()
        # through backbone.configure_openpi(...), not in __init__.
        self.set_trainable_parameters(tune_llm=tune_llm, tune_visual=tune_visual)

    def configure_openpi(
        self,
        *,
        checkpoint_path: str | None = None,
        freeze_openpi: bool | None = None,
    ) -> None:
        if checkpoint_path:
            self._load_openpi_weights(checkpoint_path)
        if freeze_openpi is not None:
            self._freeze_openpi = freeze_openpi
        self.set_trainable_parameters(self.tune_llm, self.tune_visual)

    def _load_openpi_weights(self, checkpoint_path: str) -> None:
        from safetensors.torch import load_file

        def _debug_tensor_summary(tag: str, t: torch.Tensor) -> None:
            with torch.no_grad():
                tf = t.detach()
                finite = bool(torch.isfinite(tf).all().item()) if tf.is_floating_point() else True
                nan_count = int(torch.isnan(tf).sum().item()) if tf.is_floating_point() else 0
                inf_count = int(torch.isinf(tf).sum().item()) if tf.is_floating_point() else 0
                if tf.numel() > 0:
                    stat_t = tf.float() if not tf.is_floating_point() else tf
                    min_v = float(stat_t.min().item())
                    max_v = float(stat_t.max().item())
                    mean_v = float(stat_t.mean().item())
                else:
                    min_v = max_v = mean_v = 0.0
                print(
                    f"[DEBUG_PI05_LOAD] {tag}: shape={tuple(tf.shape)} dtype={tf.dtype} "
                    f"finite={finite} nan={nan_count} inf={inf_count} "
                    f"min={min_v:.6g} max={max_v:.6g} mean={mean_v:.6g}"
                )

        ckpt_path = pathlib.Path(checkpoint_path).expanduser().resolve()
        if ckpt_path.is_dir():
            ckpt_path = ckpt_path / "model.safetensors"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"OpenPI checkpoint not found: {ckpt_path}")

        state = load_file(str(ckpt_path))
        model_state = self.pi_model.state_dict()
        model_keys = set(model_state.keys())

        def _strip_checkpoint_prefix(key: str) -> str | None:
            if key.startswith("paligemma_with_expert."):
                return key.replace("paligemma_with_expert.", "", 1)
            if key.startswith("module.paligemma_with_expert."):
                return key.replace("module.paligemma_with_expert.", "", 1)
            return None

        def _candidate_keys(k: str) -> list[str]:
            candidates = [k]

            # The converted checkpoint uses HF internals with `paligemma.model.*`,
            # while our runtime model exposes `paligemma.*`.
            if k.startswith("paligemma.model."):
                candidates.append("paligemma." + k[len("paligemma.model.") :])

            # Direct remap for language backbone path in this checkpoint:
            # paligemma.model.language_model.* -> paligemma.language_model.model.*
            if k.startswith("paligemma.model.language_model."):
                candidates.append("paligemma.language_model.model." + k[len("paligemma.model.language_model.") :])

            # Runtime model stores Gemma decoder under `paligemma.language_model.model.*`.
            if k.startswith("paligemma.language_model.layers."):
                candidates.append("paligemma.language_model.model." + k[len("paligemma.language_model.") :])
            if k.startswith("paligemma.language_model.embed_tokens."):
                candidates.append("paligemma.language_model.model." + k[len("paligemma.language_model.") :])
            if k.startswith("paligemma.language_model.norm."):
                candidates.append("paligemma.language_model.model." + k[len("paligemma.language_model.") :])

            # Checkpoint keeps lm_head directly under paligemma.
            if k == "paligemma.lm_head.weight":
                candidates.append("paligemma.language_model.lm_head.weight")

            # de-duplicate while preserving order
            out: list[str] = []
            seen = set()
            for c in candidates:
                if c not in seen:
                    out.append(c)
                    seen.add(c)
            return out

        remapped = {}
        skipped_unmatched = []
        for key, tensor in state.items():
            stripped = _strip_checkpoint_prefix(key)
            if stripped is None:
                continue
            target_key = None
            for cand in _candidate_keys(stripped):
                if cand in model_keys and tuple(model_state[cand].shape) == tuple(tensor.shape):
                    target_key = cand
                    break
            if target_key is None:
                skipped_unmatched.append(stripped)
                continue
            remapped[target_key] = tensor

        # Fill a small set of critical missing parameters with safe defaults
        # when checkpoint naming/architecture differences make exact mapping impossible.
        synthesized = {}
        embed_key = "paligemma.language_model.model.embed_tokens.weight"
        lm_head_key = "paligemma.language_model.lm_head.weight"
        if embed_key not in remapped and lm_head_key in remapped:
            if tuple(remapped[lm_head_key].shape) == tuple(model_state[embed_key].shape):
                synthesized[embed_key] = remapped[lm_head_key].to(
                    device=model_state[embed_key].device,
                    dtype=model_state[embed_key].dtype,
                )

        for mk, mv in model_state.items():
            if mk in remapped or mk in synthesized:
                continue
            if mk.endswith(".input_layernorm.weight") or mk.endswith(".post_attention_layernorm.weight"):
                synthesized[mk] = torch.ones_like(mv)
            elif mk.endswith(".input_layernorm.bias") or mk.endswith(".post_attention_layernorm.bias"):
                synthesized[mk] = torch.zeros_like(mv)
            elif mk == "gemma_expert.model.norm.weight":
                synthesized[mk] = torch.ones_like(mv)

        if synthesized:
            remapped.update(synthesized)

        if not remapped:
            raise ValueError(
                "No 'paligemma_with_expert.*' keys found in checkpoint. "
                f"checkpoint={ckpt_path}"
            )

        common_keys = [k for k in remapped.keys() if k in model_state]
        print(
            "[DEBUG_PI05_LOAD] checkpoint summary: "
            f"path={ckpt_path}, raw_keys={len(state)}, remapped_keys={len(remapped)}, "
            f"model_keys={len(model_state)}, common_keys={len(common_keys)}, "
            f"skipped_unmatched={len(skipped_unmatched)}, synthesized={len(synthesized)}"
        )
        if skipped_unmatched:
            print(f"[DEBUG_PI05_LOAD] skipped_unmatched(sample up to 10)={skipped_unmatched[:10]}")
        if synthesized:
            print(f"[DEBUG_PI05_LOAD] synthesized(sample up to 10)={list(synthesized.keys())[:10]}")

        probe_key = None
        preferred = [
            "paligemma.vision_tower.vision_model.embeddings.patch_embedding.weight",
            "paligemma.language_model.model.embed_tokens.weight",
            "paligemma.language_model.embed_tokens.weight",
        ]
        for k in preferred:
            if k in remapped and k in model_state:
                probe_key = k
                break
        if probe_key is None and common_keys:
            probe_key = common_keys[0]

        probe_before_head = None
        if probe_key is not None:
            _debug_tensor_summary(f"ckpt[{probe_key}]", remapped[probe_key])
            _debug_tensor_summary(f"model_before[{probe_key}]", model_state[probe_key])
            with torch.no_grad():
                probe_before_head = model_state[probe_key].detach().flatten()[:8].float().cpu().clone()
                print(f"[DEBUG_PI05_LOAD] model_before_head[{probe_key}]={probe_before_head.tolist()}")

        missing, unexpected = self.pi_model.load_state_dict(remapped, strict=False)
        if probe_key is not None:
            model_after = self.pi_model.state_dict()[probe_key]
            _debug_tensor_summary(f"model_after[{probe_key}]", model_after)
            with torch.no_grad():
                probe_after_head = model_after.detach().flatten()[:8].float().cpu().clone()
                print(f"[DEBUG_PI05_LOAD] model_after_head[{probe_key}]={probe_after_head.tolist()}")
                if probe_before_head is not None:
                    changed = not torch.allclose(probe_before_head, probe_after_head)
                    print(f"[DEBUG_PI05_LOAD] probe_changed={changed}")

        if missing:
            print(f"[DEBUG_PI05_LOAD] missing(sample up to 10)={missing[:10]}")
        if unexpected:
            print(f"[DEBUG_PI05_LOAD] unexpected(sample up to 10)={unexpected[:10]}")
        print(
            "[OpenPiPI05Backbone] Loaded OpenPI weights: "
            f"checkpoint={ckpt_path}, loaded_keys={len(remapped)}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
        

    def set_trainable_parameters(self, tune_llm: bool, tune_visual: bool):
        self.tune_llm = tune_llm
        self.tune_visual = tune_visual
        if self._freeze_openpi:
            self.pi_model.requires_grad_(False)
            self.pi_model.eval()
        else:
            self.pi_model.requires_grad_(True)
            self.pi_model.train(self.training)
        print(f"Tune backbone llm: {self.tune_llm} (OpenPI freeze={self._freeze_openpi})")
        print(f"Tune backbone visual: {self.tune_visual} (OpenPI freeze={self._freeze_openpi})")

    @staticmethod
    def _resolve_paligemma_tokenizer_path(path_hint: str | None) -> pathlib.Path:
        candidates: list[pathlib.Path] = []
        if path_hint:
            candidates.append(pathlib.Path(path_hint).expanduser().resolve())
        env_hint = os.environ.get("PALIGEMMA_TOKENIZER_PATH")
        if env_hint:
            candidates.append(pathlib.Path(env_hint).expanduser().resolve())
        candidates.append(pathlib.Path("~/.cache/openpi/big_vision/paligemma_tokenizer.model").expanduser().resolve())
        candidates.append(
            pathlib.Path("~/.cache/openpi/openpi-assets/checkpoints/pi05_base/assets/paligemma_tokenizer.model")
            .expanduser()
            .resolve()
        )
        for p in candidates:
            if p.exists():
                return p
        candidate_str = "\n - ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            "Could not find paligemma tokenizer model.\n"
            f"Tried:\n - {candidate_str}\n"
            "Set --paligemma-tokenizer-path or PALIGEMMA_TOKENIZER_PATH."
        )

    @staticmethod
    def _build_gemma_config(variant: str):
        # Keep this PyTorch-only to avoid importing JAX/Flax modules.
        variant_map = {
            "gemma_300m": dict(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256),
            "gemma_300m_lora": dict(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256),
            "gemma_2b": dict(width=2048, depth=18, mlp_dim=16384, num_heads=8, num_kv_heads=1, head_dim=256),
            "gemma_2b_lora": dict(width=2048, depth=18, mlp_dim=16384, num_heads=8, num_kv_heads=1, head_dim=256),
        }
        if variant not in variant_map:
            raise ValueError(f"Unsupported gemma variant for OpenPiPI05Backbone: {variant}")
        return SimpleNamespace(**variant_map[variant])

    def set_frozen_modules_to_eval_mode(self):
        if self._freeze_openpi:
            self.pi_model.eval()

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    @staticmethod
    def _make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
        # Build block/causal-like visibility from 1D mask ids -> [B, T, T].
        # `att_masks` is [B, T] where equal cumsum regions can attend each other.
        cumsum = att_masks.cumsum(dim=1)
        att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
        pad_2d_masks = pad_masks[:, None, :] & pad_masks[:, :, None]
        return att_2d_masks & pad_2d_masks

    @staticmethod
    def _prepare_attention_masks_4d(att_2d_masks: torch.Tensor) -> torch.Tensor:
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def _extract_images_and_masks(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.Tensor | None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if pixel_values.ndim == 4:
            images = [pixel_values]
            num_views = 1
        elif pixel_values.ndim == 5:
            num_views = pixel_values.shape[1]
            images = [pixel_values[:, i] for i in range(num_views)]
        else:
            raise ValueError(f"Unexpected eagle_pixel_values shape: {tuple(pixel_values.shape)}")

        bsz = pixel_values.shape[0]
        if image_sizes is None:
            masks = [torch.ones(bsz, dtype=torch.bool, device=pixel_values.device) for _ in range(num_views)]
            return images, masks

        if image_sizes.ndim == 2:
            valid = (image_sizes.sum(dim=-1) > 0).to(torch.bool)
            masks = [valid for _ in range(num_views)]
        elif image_sizes.ndim == 3:
            masks = [(image_sizes[:, i].sum(dim=-1) > 0).to(torch.bool) for i in range(num_views)]
        else:
            masks = [torch.ones(bsz, dtype=torch.bool, device=pixel_values.device) for _ in range(num_views)]
        return images, masks

    def _project_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.project_to_dim is None:
            return hidden
        in_dim = hidden.shape[-1]
        out_dim = int(self.project_to_dim)
        if out_dim == in_dim:
            return hidden
        if out_dim < in_dim:
            return hidden[..., :out_dim]
        pad = hidden.new_zeros(*hidden.shape[:-1], out_dim - in_dim)
        return torch.cat([hidden, pad], dim=-1)

    def _decode_gr00t_tokens(self, input_ids: torch.Tensor) -> list[str]:
        decoded = self._eagle_tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        cleaned = []
        for text in decoded:
            if "user\n" in text:
                text = text.split("user\n", 1)[1]
            if "assistant" in text:
                text = text.split("assistant", 1)[0]
            text = re.sub(r"<image \d+>", "", text)
            text = text.strip().replace("_", " ").replace("\n", " ")
            cleaned.append(text if text else "empty")
        return cleaned

    def _encode_pi05_prompt(
        self,
        prompts: list[str],
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token_rows = []
        mask_rows = []
        state_np = None
        if state is not None:
            # Match OpenPI model-side convention: state should be [B, S].
            if state.ndim == 3 and state.shape[1] == 1:
                state = state.squeeze(1)
            elif state.ndim == 1:
                state = state.unsqueeze(0)
            elif state.ndim != 2:
                raise ValueError(f"Unexpected state shape {tuple(state.shape)}; expected [B,S] or [B,1,S].")
            state_np = state.detach().float().cpu().numpy()

        for i, prompt in enumerate(prompts):
            if state_np is not None:
                discretized_state = np.digitize(state_np[i], bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
                state_str = " ".join(map(str, discretized_state.tolist()))
                full_prompt = f"Task: {prompt}, State: {state_str};\nAction: "
                tokens = self._pi_tokenizer.encode(full_prompt, add_bos=True)
            else:
                tokens = self._pi_tokenizer.encode(prompt, add_bos=True) + self._pi_tokenizer.encode("\n")

            if len(tokens) < self._max_token_len:
                pad_len = self._max_token_len - len(tokens)
                mask = [True] * len(tokens) + [False] * pad_len
                tokens = tokens + [0] * pad_len
            else:
                tokens = tokens[: self._max_token_len]
                mask = [True] * self._max_token_len

            token_rows.append(tokens)
            mask_rows.append(mask)

        device = state.device if state is not None else torch.device("cpu")
        tokenized = torch.tensor(token_rows, dtype=torch.long, device=device)
        token_mask = torch.tensor(mask_rows, dtype=torch.bool, device=device)
        return tokenized, token_mask

    def _embed_prefix(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        embs = []
        pad_masks = []
        att_masks = []
        raw_vit_embeds = []
        lang_bsz = int(lang_tokens.shape[0])

        for view_idx, (img, img_mask) in enumerate(zip(images, img_masks, strict=True)):
            img_emb = self.pi_model.embed_image(img)
            bsize, n_tokens, hidden = img_emb.shape
            if bsize != lang_bsz:
                if bsize != 3 * lang_bsz:
                    raise RuntimeError(
                        "Image/lang batch mismatch. Expected img_bsz == 3 * lang_bsz for 3-image grouping, "
                        f"but got img_emb.shape={tuple(img_emb.shape)}, lang_tokens.shape={tuple(lang_tokens.shape)}"
                    )

                group = 3
                # Group consecutive image embeddings (0,1,2), (3,4,5), ... into one sample.
                img_emb = img_emb.view(lang_bsz, group, n_tokens, hidden).reshape(lang_bsz, group * n_tokens, hidden)
                img_mask = img_mask.view(lang_bsz, group)
                token_mask = img_mask[:, :, None].expand(lang_bsz, group, n_tokens).reshape(lang_bsz, group * n_tokens)
                if not self._shape_debug_printed:
                    print(
                        "[OpenPiPI05Backbone][shape-debug] forced 3-image grouping:",
                        f"view={view_idx}, before=({bsize},{n_tokens},{hidden}),",
                        f"after={tuple(img_emb.shape)}, lang_bsz={lang_bsz}, group={group}",
                    )
            else:
                token_mask = img_mask[:, None].expand(bsize, n_tokens)

            raw_vit_embeds.append(img_emb)
            bsize, n_tokens = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(token_mask)
            att_masks += [0] * n_tokens

        lang_emb = self.pi_model.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * (lang_emb.shape[-1] ** 0.5)
        if not self._shape_debug_printed:
            print(
                "[OpenPiPI05Backbone][shape-debug]",
                f"num_image_streams={len(images)}",
                f"lang_tokens={tuple(lang_tokens.shape)}",
                f"lang_emb={tuple(lang_emb.shape)}",
                f"image_embs={[tuple(x.shape) for x in embs]}",
            )
            self._shape_debug_printed = True
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :].expand(pad_masks.shape[0], -1)
        raw_vit = torch.cat(raw_vit_embeds, dim=0) if raw_vit_embeds else embs.new_zeros(0)
        return embs, pad_masks, att_masks, raw_vit

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        def _debug_tensor_stats(name: str, tensor: torch.Tensor | None) -> None:
            if tensor is None:
                print(f"[DEBUG_PI05] {name}: None")
                return
            with torch.no_grad():
                t = tensor.detach()
                shape = tuple(t.shape)
                dtype = t.dtype
                finite = torch.isfinite(t).all().item() if t.is_floating_point() else True
                nan_count = int(torch.isnan(t).sum().item()) if t.is_floating_point() else 0
                inf_count = int(torch.isinf(t).sum().item()) if t.is_floating_point() else 0
                if t.numel() > 0:
                    tf = t.float() if not t.is_floating_point() else t
                    min_v = float(tf.min().item())
                    max_v = float(tf.max().item())
                    mean_v = float(tf.mean().item())
                else:
                    min_v = max_v = mean_v = 0.0
                print(
                    f"[DEBUG_PI05] {name}: shape={shape} dtype={dtype} "
                    f"finite={finite} nan={nan_count} inf={inf_count} "
                    f"min={min_v:.6g} max={max_v:.6g} mean={mean_v:.6g}"
                )

        self.set_frozen_modules_to_eval_mode()
        pixel_values = vl_input["eagle_pixel_values"]
        image_sizes = vl_input.get("eagle_image_sizes")
        prompts = self._decode_gr00t_tokens(vl_input["eagle_input_ids"].long())
        lang_tokens, lang_masks = self._encode_pi05_prompt(prompts, vl_input.get("state"))

        images, img_masks = self._extract_images_and_masks(pixel_values, image_sizes)

        ctx = torch.no_grad() if self._freeze_openpi else contextlib.nullcontext()
        with ctx:
            if not self._debug_param_printed:
                try:
                    sample_name, sample_param = next(self.pi_model.named_parameters())
                    sample_flat = sample_param.detach().flatten()
                    head_vals = sample_flat[:5].float().cpu().tolist() if sample_flat.numel() > 0 else []
                    print(
                        f"[DEBUG_PI05] sample_param name={sample_name} "
                        f"shape={tuple(sample_param.shape)} dtype={sample_param.dtype} "
                        f"first5={head_vals}"
                    )
                except StopIteration:
                    print("[DEBUG_PI05] sample_param: no parameters found")
                self._debug_param_printed = True

            #_debug_tensor_stats("input.pixel_values", pixel_values)
            #_debug_tensor_stats("input.eagle_input_ids", vl_input.get("eagle_input_ids"))
            #_debug_tensor_stats("input.state", vl_input.get("state"))
            #_debug_tensor_stats("input.lang_tokens", lang_tokens)

            prefix_embs, pad_masks, att_masks, raw_vit_embeds = self._embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )
            #_debug_tensor_stats("mid.prefix_embs", prefix_embs)
            #_debug_tensor_stats("mid.pad_masks", pad_masks)
            #_debug_tensor_stats("mid.att_masks", att_masks)
            #_debug_tensor_stats("mid.raw_vit_embeds", raw_vit_embeds)
            att_2d_masks = self._make_att_2d_masks(pad_masks, att_masks)
            position_ids = torch.cumsum(pad_masks, dim=1) - 1
            att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)
            #_debug_tensor_stats("mid.att_2d_masks", att_2d_masks)
            #_debug_tensor_stats("mid.att_2d_masks_4d", att_2d_masks_4d)
            #_debug_tensor_stats("mid.position_ids", position_ids)
            outputs, _ = self.pi_model.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=False,
            )
            prefix_output = outputs[0]
            #_debug_tensor_stats("output.prefix_output", prefix_output)

        #backbone_features = self._project_hidden(prefix_output)
        return BatchFeature(
            data={
                "backbone_features": prefix_output,
                "backbone_attention_mask": pad_masks,
                "raw_vit_embeds": raw_vit_embeds,
            }
        )
