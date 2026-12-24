"""One shared greedy decoding/commit loop with method-specific proposals.

No reference answers or previous experiment outputs are read by this module.
Tokenization, request-local method state, prefill and all proposal/verification
costs are inside the request wall-clock. File serialization happens afterward.
"""
from __future__ import annotations

from collections import defaultdict
from time import perf_counter

from .io import value_hash


def render_question(tokenizer, question):
    protocol = question.get("prompt_protocol", {})
    if "serialized_prompt" in question:
        serialized = question["serialized_prompt"]
    else:
        messages = question.get("messages")
        if messages is None:
            messages = []
            if protocol.get("system_prompt"):
                messages.append({"role": "system", "content": protocol["system_prompt"]})
            messages.append({"role": "user", "content": question["turns"][0]})
        options = dict(protocol.get("chat_template_kwargs", {}))
        if protocol.get("date_string"):
            options["date_string"] = protocol["date_string"]
        serialized = tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True, **options)
    encoded = tokenizer(serialized, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded.input_ids)
    source_range = None
    if question.get("source_char_span") is not None:
        source_text = question["turns"][0]
        begin, end = question["source_char_span"]
        if not 0 <= begin <= end <= len(source_text):
            raise ValueError("invalid before-code character span")
        # Llama's official chat template strips message-edge whitespace.
        # Coordinates are in the original user text, so retain its offset.
        stripped = source_text.strip()
        leading = len(source_text)-len(source_text.lstrip())
        user_origin = serialized.index(stripped)-leading
        left = user_origin + begin
        right = user_origin + end
        selected = [i for i, (a, b) in enumerate(encoded.offset_mapping)
                    if b > a and a >= left and b <= right]
        if begin == end:
            selected = []
        if begin != end and (not selected or selected != list(range(selected[0], selected[-1] + 1))):
            raise ValueError("before-code tokens are not contiguous")
        source_range = [selected[0], selected[-1] + 1] if selected else [0, 0]
    if not ids:
        raise ValueError("empty tokenized prompt")
    return ids, source_range


def final_alignment(backend, input_tokens, output_tokens, rounds, needs_draft):
    """Confirm materialized prefix alignment without forwarding the last pending token."""
    pending = bool(rounds and rounds[-1].get("terminal_without_forward"))
    target = backend.target_length
    draft = backend.draft_length
    features = backend._queued_feature_count()
    expected_cached = input_tokens + output_tokens - int(pending)
    if target != expected_cached:
        raise RuntimeError("final confirmed KV length differs from output/pending convention")
    if needs_draft:
        if target - draft != features:
            raise RuntimeError("final DFlash cache and queued target features are misaligned")
    elif features != 0 or draft != 0:
        raise RuntimeError("pure target method retained unexpected DFlash state")
    return {"final_target_cached_tokens": target,
            "final_cached_generated_tokens": target-input_tokens,
            "terminal_pending_not_cached": pending,
            "final_feature_queue_tokens": features, "final_draft_cached_tokens": draft,
            "final_alignment_passed": True}


def run_request(backend, strategy, question, tokenizer, config, *, ledger=None,
                max_new_tokens=None, trace=True):
    import torch
    from model.draft_tree_decoding.tree import FrozenTree
    from model.ngram_dflash_ablation.types import SourceSpan

    if ledger:
        ledger.check()
    torch.cuda.synchronize(backend.device)
    torch.cuda.reset_peak_memory_stats(backend.device)
    started = perf_counter()
    stats = defaultdict(float)
    phase = perf_counter()
    ids, before = render_question(tokenizer, question)
    stats["tokenization_seconds"] = perf_counter() - phase
    limit = int(question["max_new_tokens"] if max_new_tokens is None else max_new_tokens)
    if limit < 1 or len(ids) + limit > backend.max_context:
        raise ValueError(f"context/output capacity exceeded: {question['question_id']}")
    stops = frozenset(config["stop_ids"])
    needs_draft = bool(getattr(strategy, "needs_dflash", False))
    backend.cfg.update(config)
    backend.set_capture_dflash_features(needs_draft)
    backend.cfg["source_before_range"] = before
    backend.reset()
    prompt_source = (SourceSpan(("prompt", question["question_id"]), tuple(ids)),)
    phase = perf_counter()
    pending, full_logits = backend.prefill_with_logits(
        torch.tensor([ids], dtype=torch.long, device=backend.device),
        full_logits=bool(getattr(strategy, "needs_full_prompt_logits", False)))
    torch.cuda.synchronize(backend.device)
    stats["prefill_seconds"] = perf_counter() - phase
    stats["time_to_first_token_seconds"] = perf_counter() - started
    phase = perf_counter()
    strategy.on_prefill(ids, pending, full_logits)
    torch.cuda.synchronize(backend.device)
    stats["method_initialization_seconds"] = perf_counter() - phase
    del full_logits
    context = list(ids)
    generated, rounds = [], []
    decode_started = perf_counter()
    while len(generated) < limit:
        if ledger:
            ledger.check()
        remain = limit - len(generated)
        old_length = backend.target_length
        if old_length != len(context):
            raise RuntimeError("target KV and confirmed context disagree")
        if pending in stops or remain == 1:
            # The pending root was already selected by target logits. No
            # extra target forward is required after a final output token.
            generated.append(int(pending))
            context.append(int(pending))
            rounds.append({"round": len(rounds), "output_offset": len(generated)-1,
                           "committed": [int(pending)], "tree_nodes": 0,
                           "accepted_extra": 0, "terminal_without_forward": True})
            break
        round_started = perf_counter()
        if getattr(strategy, "is_ar", False):
            phase = perf_counter()
            logits = backend.autoregressive_step(int(pending))
            torch.cuda.synchronize(backend.device)
            committed = [int(pending)]
            next_pending = int(logits.argmax().item())
            metadata, tree_nodes, path = {}, 1, [0]
            tree = FrozenTree((int(pending),), (-1,))
            verify_seconds = perf_counter() - phase
            stats["target_verify_seconds"] += verify_seconds
            commit_seconds, proposal_seconds, update_seconds = 0.0, 0.0, 0.0
        else:
            phase = perf_counter()
            context.append(int(pending))
            try:
                proposal = strategy.propose(
                    context, getattr(strategy, "source_spans", prompt_source), backend,
                    round_started=round_started, remaining_tokens=remain)
            finally:
                context.pop()
            torch.cuda.synchronize(backend.device)
            proposal_seconds = perf_counter() - phase
            stats["proposal_seconds"] += proposal_seconds
            tree = proposal.tree
            metadata = dict(proposal.metadata)
            if tree.tokens[0] != pending or len(tree.tokens) > int(config.get("tree_nodes", 60)):
                raise RuntimeError("invalid proposal root or node budget")
            phase = perf_counter()
            logits, features = backend.verify(tree)
            torch.cuda.synchronize(backend.device)
            verify_seconds = perf_counter() - phase
            stats["target_verify_seconds"] += verify_seconds
            phase = perf_counter()
            next_tokens = logits.argmax(dim=-1).tolist()
            path, _ = tree.greedy_path(next_tokens)
            path = path[:remain]
            for position, node in enumerate(path):
                if tree.tokens[node] in stops:
                    path = path[:position+1]
                    break
            next_pending = int(next_tokens[path[-1]])
            backend.commit(path, features, old_length)
            torch.cuda.synchronize(backend.device)
            commit_seconds = perf_counter() - phase
            stats["commit_seconds"] += commit_seconds
            phase = perf_counter()
            strategy.on_verified(tree, logits)
            committed = [int(tree.tokens[node]) for node in path]
            strategy.on_commit(committed)
            torch.cuda.synchronize(backend.device)
            update_seconds = perf_counter() - phase
            stats["method_update_seconds"] += update_seconds
            tree_nodes = len(tree.tokens)
            bridge = getattr(proposal, "bridge_result", None)
            if bridge is not None:
                from model.ngram_dflash_ablation.decoder import summarize_bridge_path
                summary = summarize_bridge_path(bridge, path)
                metadata.update(summary)
                for name in ("source_lookup_seconds", "source_tree_seconds", "planning_seconds"):
                    if hasattr(bridge, name):
                        metadata[name] = float(getattr(bridge, name))
        row = {"round": len(rounds), "output_offset": len(generated),
               "before": old_length, "committed": committed,
               "tree_nodes": tree_nodes, "accepted_extra": len(committed)-1,
               "path": list(path), "proposal_seconds": proposal_seconds,
               "target_verify_seconds": verify_seconds, "commit_seconds": commit_seconds,
               "method_update_seconds": update_seconds,
               "round_seconds": perf_counter()-round_started, **metadata}
        if trace:
            row["tree_tokens"] = list(tree.tokens)
            row["tree_parents"] = list(tree.parents)
        rounds.append(row)
        generated.extend(committed)
        context.extend(committed)
        pending = next_pending
        if committed[-1] in stops:
            break
    torch.cuda.synchronize(backend.device)
    stats["decode_seconds"] = perf_counter() - decode_started
    phase = perf_counter()
    text = tokenizer.decode(generated, skip_special_tokens=True)
    stats["detokenization_seconds"] = perf_counter() - phase
    stats["e2e_seconds"] = perf_counter()-started
    stats["generated_tokens"] = len(generated)
    stats["target_rounds"] = sum(row["tree_nodes"] > 0 for row in rounds)
    stats["target_verify_nodes"] = sum(row["tree_nodes"] for row in rounds)
    stats["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(backend.device)
    stats["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(backend.device)
    alignment = final_alignment(backend, len(ids), len(generated), rounds, needs_draft)
    return {"question_id": str(question["question_id"]), "task_id": question["task_id"],
            "cluster_id": question["cluster_id"], "dataset": question["dataset"],
            "partition": question["partition"], "category": question.get("category"),
            "tokens": generated, "text": text, "input_tokens": len(ids),
            "prompt_token_sha256": value_hash(ids), "output_token_sha256": value_hash(generated),
            "source_before_range": before, "max_new_tokens": limit,
            "stop_reason": "eos" if generated and generated[-1] in stops else "max_new_tokens",
            "stats": dict(stats), "rounds": rounds, **alignment}
