"""GPU backend for training-free DFlash plus explicit-source bridge trees.

This module deliberately loads only the pinned Llama tree verifier from the
EAGLE mirror.  It does not load or call the EAGLE drafter.  Target hidden
states needed by DFlash are captured from the same target forwards that fill
the verifier KV cache, so target computation is not duplicated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable, Sequence

import torch

from model.draft_tree_decoding.tree import FrozenTree

from .bridge import BridgeTreeResult, build_edit_bridge_tree
from .source_index import SourceBridgeIndex
from .types import SourceSpan, normalize_token_ids


DEFAULT_TARGET_LAYERS = (1, 8, 15, 22, 29)


@dataclass(frozen=True, slots=True)
class DFlashTreeProposal:
    """One all-MASK DFlash row and its budgeted external-source tree."""

    tree_result: BridgeTreeResult
    draft_token_ids: tuple[int, ...]
    draft_logprobs: tuple[float, ...]
    draft_cache_before: int
    draft_cache_after: int
    round_gate_skipped: bool = False


@dataclass(frozen=True, slots=True)
class DFlashDraftRow:
    """One shared DFlash forward, including probabilities for tree planners."""

    full_draft_logits: torch.Tensor  # [draft_positions, vocabulary]
    draft_token_ids: tuple[int, ...]
    draft_logprobs: tuple[float, ...]
    draft_cache_before: int
    draft_cache_after: int


def _vendor_path(config: dict) -> Path:
    explicit = config.get("vendor_path")
    if explicit:
        return Path(explicit)
    return Path(__file__).resolve().parents[1] / "dtd_vendor" / "third_party" / "EAGLE"


def _validated_positive_int(config: dict, name: str, default: int) -> int:
    value = config.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class DFlashBridgeBackend:
    """Single-GPU target verifier and DFlash proposal backend.

    The target KV cache contains the confirmed context.  The DFlash cache may
    lag behind it; ``feature_queue`` contains exactly the target features for
    that lag.  A proposal consumes the queue and crops its temporary MASK
    block, restoring ``draft_length == target_length`` before verification.
    """

    def __init__(self, config: dict):
        self.cfg = dict(config)
        self.load_drafter = self.cfg.get("load_drafter", True)
        if not isinstance(self.load_drafter, bool):
            raise ValueError("load_drafter must be a boolean")
        for name in (("target", "drafter") if self.load_drafter else ("target",)):
            if not self.cfg.get(name):
                raise ValueError(f"missing required config field: {name}")
        self.device = torch.device(self.cfg.get("device", "cuda:0"))
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("DFlashBridgeBackend requires CUDA")
        self.max_context = _validated_positive_int(self.cfg, "max_context", 2048)
        self.node_budget = _validated_positive_int(self.cfg, "tree_nodes", 60)
        self.capacity = self.max_context + self.node_budget
        self.target_layer_ids = tuple(self.cfg.get("target_layer_ids", DEFAULT_TARGET_LAYERS))
        if self.target_layer_ids != DEFAULT_TARGET_LAYERS:
            raise ValueError(f"target_layer_ids must equal {DEFAULT_TARGET_LAYERS}")
        self.numerical_backend = self.cfg.get("numerical_backend", "upstream")
        if self.numerical_backend not in ("upstream", "invariant_bf16_v1", "sdpa_bf16_v1"):
            raise ValueError("numerical_backend must be upstream, invariant_bf16_v1, or sdpa_bf16_v1")

        vendor = _vendor_path(self.cfg)
        if not (vendor / "eagle" / "model" / "modeling_llama_kv.py").is_file():
            raise RuntimeError(f"pinned EAGLE verifier not found at {vendor}")
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from eagle.model.kv_cache import initialize_past_key_values
        import eagle.model.modeling_llama_kv as verifier_module
        expected_verifier = (vendor / "eagle" / "model" / "modeling_llama_kv.py").resolve()
        if Path(verifier_module.__file__).resolve() != expected_verifier:
            raise RuntimeError(
                f"loaded verifier {verifier_module.__file__} instead of pinned {expected_verifier}"
            )
        LlamaForCausalLM = verifier_module.LlamaForCausalLM
        from transformers import AutoModel, DynamicCache

        torch.manual_seed(self.cfg.get("seed", 1234))
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = self.cfg.get(
            "allow_bf16_reduced_precision_reduction", False
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        load_options = dict(
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map={"": str(self.device)},
            low_cpu_mem_usage=True,
        )
        self.target = LlamaForCausalLM.from_pretrained(self.cfg["target"], **load_options).eval()
        self.draft = None
        if self.load_drafter:
            self.draft = AutoModel.from_pretrained(
                self.cfg["drafter"], trust_remote_code=True,
                attn_implementation=self.cfg.get("draft_attn_implementation", "eager"),
                **load_options,
            ).eval()
            if tuple(self.draft.target_layer_ids) != self.target_layer_ids:
                raise ValueError("DFlash target hidden-layer IDs differ from the runtime contract")
            if self.target.config.vocab_size != self.draft.config.vocab_size:
                raise ValueError("target and DFlash vocabularies differ")
        self.block_size = int(self.draft.block_size) if self.draft is not None else 2
        self.mask_token_id = int(self.draft.mask_token_id) if self.draft is not None else 0
        if self.block_size < 2:
            raise ValueError("DFlash block_size must be at least two")
        if self.node_budget < self.block_size:
            raise ValueError("tree_nodes must preserve the complete DFlash baseline path")
        if not 0 <= self.mask_token_id < self.target.config.vocab_size:
            raise ValueError("DFlash mask_token_id is outside the target vocabulary")

        self.kv, self.data, self.lengths = initialize_past_key_values(
            self.target, max_length=self.capacity
        )
        self.invariant_target = None
        self.sdpa_target = None
        if self.numerical_backend == "invariant_bf16_v1":
            from .invariant_target import InvariantDFlashTarget

            self.invariant_target = InvariantDFlashTarget(
                self.target, max_context=self.capacity
            ).eval()
        elif self.numerical_backend == "sdpa_bf16_v1":
            from paper.sdpa_target import SdpaLlamaTarget

            self.sdpa_target = SdpaLlamaTarget(
                self.target, max_context=self.capacity,
                prefill_backend=self.cfg.get("sdpa_prefill_backend", "auto"),
                verify_backend=self.cfg.get("sdpa_verify_backend", "auto"),
                feature_layer_ids=self.target_layer_ids,
                kernel_log_limit=self.cfg.get("sdpa_kernel_log_limit", 128),
            ).eval()
        self._DynamicCache = DynamicCache
        self._draft_cache = DynamicCache()
        self.feature_queue: list[torch.Tensor] = []
        self._capture: dict[int, torch.Tensor] | None = None
        self._hook_handles = []
        if self.invariant_target is None and self.sdpa_target is None:
            for layer_id in self.target_layer_ids:
                self._hook_handles.append(
                    self.target.model.layers[layer_id].register_forward_hook(
                        self._make_hidden_hook(layer_id)
                    )
                )
        self.proposal_calls = 0
        self.draft_calls = 0
        self._last_verify_tree = None
        self.set_capture_dflash_features(self.cfg.get("capture_dflash_features", self.load_drafter))
        self.vendor_path = str(vendor.resolve())

    def _make_hidden_hook(self, layer_id: int):
        def capture(_module, _args, output):
            if self._capture is not None:
                self._capture[layer_id] = output[0] if isinstance(output, (tuple, list)) else output
        return capture

    def _capture_forward(self, forward, *args, **kwargs):
        if not self.cfg.get("capture_dflash_features", True):
            output = forward(*args, **kwargs)
            # Pure methods use the same target but need no feature concatenation.
            ids = args[0]
            return output, self.target.model.embed_tokens.weight.new_empty((1, ids.shape[1], 0))
        if self._capture is not None:
            raise RuntimeError("nested target feature capture is unsupported")
        self._capture = {}
        try:
            output = forward(*args, **kwargs)
            missing = set(self.target_layer_ids) - set(self._capture)
            if missing:
                raise RuntimeError(f"target hooks missed hidden layers: {sorted(missing)}")
            features = torch.cat([self._capture[i] for i in self.target_layer_ids], dim=-1)
            return output, features
        finally:
            self._capture = None

    def _target_forward(self, *args, **kwargs):
        return self._capture_forward(self.target, *args, **kwargs)

    @property
    def target_length(self) -> int:
        values = self.lengths.tolist()
        if min(values) != max(values):
            raise RuntimeError("unequal target KV lengths")
        return int(values[0])

    @property
    def draft_length(self) -> int:
        return int(self._draft_cache.get_seq_length())

    def reset(self):
        self.lengths.zero_()
        self.target.model.tree_mask = None
        self._draft_cache = self._DynamicCache()
        self.feature_queue.clear()
        self._last_verify_tree = None

    def set_capture_dflash_features(self, enabled: bool):
        if not isinstance(enabled, bool):
            raise ValueError("capture_dflash_features must be a boolean")
        # Target features are also captured by untimed alignment diagnostics
        # without loading a drafter. draft_row separately enforces its model.
        self.cfg["capture_dflash_features"] = enabled

    def kernel_log(self):
        return self.sdpa_target.kernel_log() if self.sdpa_target is not None else {}

    def last_verification_metadata(self):
        tree = self._last_verify_tree
        if tree is None:
            return None
        return {"tokens": list(tree.tokens), "parents": list(tree.parents),
                "depths": list(tree.depths()), "old_length": self._last_verify_old_length}

    def _shared_forward(self, ids, *, tree=None, last_logits_only=False):
        target = self.sdpa_target or self.invariant_target
        if target is None:
            if tree is not None:
                self.target.model.tree_mask = tree.buffers(self.device)[1] if len(tree.tokens) > 1 else None
                positions = torch.tensor(tree.depths(), device=self.device)[None] + self.target_length
                output, features = self._target_forward(
                    ids, past_key_values=self.kv, position_ids=positions,
                    use_cache=True, return_dict=True)
                logits = output.logits
            else:
                output, features = self._capture_forward(
                    self.target.model, ids, past_key_values=self.kv,
                    use_cache=True, return_dict=True)
                hidden = output[0][:, -1:] if last_logits_only else output[0]
                logits = self.target.lm_head(hidden)
            return logits, features
        output, logits, _ = target(
            ids, past_key_values=self.kv, tree=tree, last_logits_only=last_logits_only,
            capture_features=self.cfg.get("capture_dflash_features", True))
        features = (torch.cat(output["hidden_states"], dim=-1)
                    if output["hidden_states"] else logits.new_empty((1, ids.shape[1], 0)))
        return logits, features

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> int:
        return self.prefill_with_logits(input_ids, full_logits=False)[0]

    @torch.inference_mode()
    def prefill_with_logits(self, input_ids: torch.Tensor, *, full_logits=False):
        ids = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("prefill expects one nonempty request")
        if ids.shape[1] > self.max_context:
            raise ValueError("prompt exceeds max_context")
        self.reset()
        last_logits, features = self._shared_forward(ids, last_logits_only=not full_logits)
        if features.shape[-1]:
            self.feature_queue.append(features)
        if self.target_length != ids.shape[1]:
            raise RuntimeError("target KV length disagrees with prefill length")
        return int(last_logits[0, -1].argmax().item()), last_logits

    @torch.inference_mode()
    def autoregressive_step(self, token_id: int):
        if self.target_length >= self.max_context:
            raise ValueError("AR step exceeds context capacity")
        ids = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        logits, features = self._shared_forward(ids, last_logits_only=True)
        if features.shape[-1]:
            self.feature_queue.append(features)
        return logits[0, -1]

    ar_step = autoregressive_step

    @torch.inference_mode()
    def draft_row(self, confirmed_through_root: Sequence[int]) -> DFlashDraftRow:
        if self.draft is None or not self.cfg.get("capture_dflash_features", True):
            raise RuntimeError("DFlash proposal requires a loaded drafter and feature capture")
        confirmed = normalize_token_ids(confirmed_through_root, name="confirmed_through_root")
        if len(confirmed) != self.target_length + 1:
            raise ValueError("confirmed_through_root must include one clean root after target KV")
        cache_before = self.draft_length
        lag = self.target_length - cache_before
        if lag <= 0 or self._queued_feature_count() != lag:
            raise RuntimeError("DFlash feature queue is not aligned with target/draft KV lengths")
        target_hidden = torch.cat(self.feature_queue, dim=1)
        block_ids = torch.full((1, self.block_size), self.mask_token_id, dtype=torch.long, device=self.device)
        block_ids[0, 0] = confirmed[-1]
        noise_embedding = self.target.model.embed_tokens(block_ids)
        position_ids = torch.arange(cache_before, self.target_length + self.block_size, device=self.device)[None]
        draft_hidden = self.draft(
            target_hidden=target_hidden, noise_embedding=noise_embedding,
            position_ids=position_ids, past_key_values=self._draft_cache,
            use_cache=True, is_causal=False)[:, -self.block_size + 1:]
        self._draft_cache.crop(self.target_length)
        if self.draft_length != self.target_length:
            raise RuntimeError("DFlash cache crop failed to restore confirmed prefix")
        self.feature_queue.clear()
        logits = self.target.lm_head(draft_hidden)
        predictions = logits.argmax(dim=-1)
        selected = torch.log_softmax(logits.float(), dim=-1).gather(-1, predictions.unsqueeze(-1)).squeeze(-1)
        self.draft_calls += 1
        return DFlashDraftRow(
            full_draft_logits=logits[0],
            draft_token_ids=tuple(int(token) for token in predictions[0].tolist()),
            draft_logprobs=tuple(float(value) for value in selected[0].tolist()),
            draft_cache_before=cache_before, draft_cache_after=self.draft_length)

    def _queued_feature_count(self) -> int:
        return sum(int(part.shape[1]) for part in self.feature_queue)

    @torch.inference_mode()
    def propose_tree(
        self,
        confirmed_through_root: Sequence[int],
        source_spans: Sequence[SourceSpan],
        *,
        bridge_depths: Iterable[int] = (1, 2, 3),
        ngram_sizes: Iterable[int] = (6, 5, 4, 3),
        source_tail_tokens: int = 8,
        node_budget: int | None = None,
        source_index: SourceBridgeIndex | None = None,
        max_occurrences_per_query: int | None = None,
        max_candidates: int | None = None,
        round_started: float | None = None,
        remaining_tokens: int | None = None,
    ) -> DFlashTreeProposal:
        confirmed = normalize_token_ids(
            confirmed_through_root, name="confirmed_through_root"
        )
        if len(confirmed) != self.target_length + 1:
            raise ValueError("confirmed_through_root must equal target context plus the clean root")
        budget = self.node_budget if node_budget is None else node_budget
        if (isinstance(budget, bool) or not isinstance(budget, int) or
                not self.block_size <= budget <= self.node_budget):
            raise ValueError(
                "node_budget must preserve the DFlash baseline and not exceed tree_nodes"
            )
        spans = tuple(source_spans)
        if any(not isinstance(span, SourceSpan) for span in spans):
            raise TypeError("source_spans must contain SourceSpan values")
        if len({span.source_id for span in spans}) != len(spans):
            raise ValueError("source_spans must have unique source_id values")
        if source_index is not None:
            if not isinstance(source_index, SourceBridgeIndex):
                raise TypeError("source_index must be a SourceBridgeIndex or None")
            if source_index.source_spans != spans:
                raise ValueError("source_index was built from different source_spans")
        depths = tuple(bridge_depths)
        sizes = tuple(ngram_sizes)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
               for value in depths):
            raise ValueError("bridge_depths must contain nonnegative integers")
        if (not sizes or any(isinstance(value, bool) or not isinstance(value, int) or value < 1
                             for value in sizes)):
            raise ValueError("ngram_sizes must contain positive integers")
        if (isinstance(source_tail_tokens, bool) or
                not isinstance(source_tail_tokens, int) or source_tail_tokens < 0):
            raise ValueError("source_tail_tokens must be a nonnegative integer")
        for name, value in (("max_occurrences_per_query", max_occurrences_per_query),
                            ("max_candidates", max_candidates)):
            if value is not None and (
                    isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if (source_index is not None and max_occurrences_per_query is not None and
                max_occurrences_per_query > source_index.max_occurrences_per_query):
            raise ValueError("max_occurrences_per_query exceeds source index capacity")
        row = self.draft_row(confirmed)
        cache_before = row.draft_cache_before
        draft_ids, draft_logprobs = row.draft_token_ids, row.draft_logprobs
        round_gate_skipped = False
        if self.cfg.get("round_gate_model") is not None:
            from .round_gate import features as gate_features, predict as gate_predict
            gate_values = gate_features(
                draft_logprobs, len(confirmed) - 1,
                int(self.cfg.get("prior_source_hit_rounds", 0)),
                int(self.cfg.get("prior_bridge_rounds", 0)))
            round_gate_skipped = gate_predict(
                self.cfg["round_gate_model"], gate_values) <= 0
        result = build_edit_bridge_tree(
            () if round_gate_skipped else spans,
            confirmed,
            draft_ids,
            draft_logprobs=draft_logprobs,
            bridge_depths=() if round_gate_skipped else depths,
            ngram_sizes=sizes,
            source_tail_tokens=source_tail_tokens,
            node_budget=budget,
            source_index=None if round_gate_skipped else source_index,
            max_occurrences_per_query=max_occurrences_per_query,
            max_candidates=max_candidates,
            candidate_policy="legacy" if round_gate_skipped else self.cfg.get("candidate_policy", "legacy"),
            candidate_calibration=self.cfg.get("candidate_calibration"),
            prefix_model=self.cfg.get("prefix_model"),
            latency_model=self.cfg.get("latency_model"),
            round_started=round_started,
            remaining_tokens=remaining_tokens,
            tail_extension_mode=self.cfg.get("tail_extension_mode", "none"),
            tail_extension_length=self.cfg.get("tail_extension_length", 12),
            ngram_strategy=self.cfg.get("ngram_strategy", "first"),
            tail_cap_table=self.cfg.get("tail_cap_table"),
        )
        self.proposal_calls += 1
        return DFlashTreeProposal(
            tree_result=result,
            draft_token_ids=draft_ids,
            draft_logprobs=draft_logprobs,
            draft_cache_before=cache_before,
            draft_cache_after=self.draft_length,
            round_gate_skipped=round_gate_skipped,
        )

    @torch.inference_mode()
    def verify(self, tree: FrozenTree):
        if not isinstance(tree, FrozenTree):
            raise TypeError("tree must be a FrozenTree")
        old_length = self.target_length
        if old_length + len(tree.tokens) > self.capacity:
            raise ValueError("tree verification exceeds target KV capacity")
        tokens = torch.tensor([tree.tokens], dtype=torch.long, device=self.device)
        logits, features = self._shared_forward(tokens, tree=tree)
        self._last_verify_tree = tree
        self._last_verify_old_length = old_length
        return logits[0], features

    @torch.inference_mode()
    def commit(self, path: Sequence[int], features: torch.Tensor, old_length: int):
        path = tuple(path)
        if not path or path[0] != 0 or len(set(path)) != len(path):
            raise ValueError("path must be a nonempty tree path beginning at root node zero")
        if old_length != self.target_length - features.shape[1]:
            raise ValueError("old_length does not describe the just-verified target tree")
        tree = self._last_verify_tree
        if tree is not None and (
                old_length != self._last_verify_old_length
                or any(node < 0 or node >= len(tree.tokens) for node in path)
                or any(tree.parents[child] != parent for parent, child in zip(path, path[1:]))):
            raise ValueError("commit must follow the just-verified root-to-node path")
        if list(path) != list(range(len(path))):
            select = torch.tensor(path, dtype=torch.long, device=self.device) + old_length
            for storage in self.data:
                accepted = storage.index_select(-2, select.to(storage.device))
                storage[..., old_length : old_length + len(path), :].copy_(accepted)
        self.lengths.fill_(old_length + len(path))
        if features.shape[-1]:
            selected = features if list(path) == list(range(len(path))) and features.shape[1] == len(path) else features.index_select(
                1, torch.tensor(path, dtype=torch.long, device=features.device)
            )
            self.feature_queue.append(selected)
        self.target.model.tree_mask = None
        self._last_verify_tree = None

    def close(self):
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
