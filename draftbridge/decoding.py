"""The decoding loop. All hosts and all modes share it."""
from dataclasses import dataclass
from time import perf_counter_ns

import torch

from .bridge import DraftBridge, FrozenTree
from .gate import AlwaysSkip, CostGate
from .lookups import PldLookup, SamLookup


@dataclass(frozen=True)
class Mode:
    draft: bool = True           # False: autoregressive decoding
    retrieval: str | None = None  # 'bridge', 'pld' or 'sam'
    gate: str | None = None      # on a root match: None drafts, 'always' skips, 'cost' decides by timing
    merge: bool = False          # query along the draft and merge
    floor: bool = True           # apply the mass floor theta


MODES = {
    'ar': Mode(draft=False),
    'native': Mode(),
    'draftbridge': Mode(retrieval='bridge', gate='cost', merge=True),
    # Component study
    'root': Mode(retrieval='bridge', gate='always'),
    'fixed': Mode(retrieval='bridge', merge=True, floor=False),
    # Gate policies
    'no_gate': Mode(retrieval='bridge', merge=True),
    'always_skip': Mode(retrieval='bridge', gate='always', merge=True),
    # Retrieval-swap controls
    'pld_lookup': Mode(retrieval='pld', gate='always'),
    'sam_lookup': Mode(retrieval='sam', gate='always'),
}


def tick():
    torch.cuda.synchronize()
    return perf_counter_ns()


class Decoder:
    """Greedy decoding with one host. Every mode returns the tokens of the target's own AR."""

    def __init__(self, host, settings):
        self.host, self.settings = host, settings

    def _retrieval(self, mode, prompt):
        s = self.settings
        if mode.retrieval == 'bridge':
            return DraftBridge(prompt, widths=s.widths, occurrences=s.occurrences, tail=s.tail,
                               theta=s.theta if mode.floor else 0.)
        if mode.retrieval == 'pld':
            return PldLookup(prompt, **s.pld_lookup)
        if mode.retrieval == 'sam':
            return SamLookup(prompt, **s.sam_lookup)
        return None

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens, mode='draftbridge', trace=False):
        """Decode one request. `trace` keeps the verified tree of every round."""
        host, s, m = self.host, self.settings, MODES[mode]
        ids = list(ids)
        if not ids or max_new_tokens < 1 or len(ids) + max_new_tokens > host.capacity:
            raise ValueError(f'{len(ids)} prompt + {max_new_tokens} new tokens, capacity {host.capacity}')
        host.begin(m.draft)
        started = tick()
        pending = host.prefill(ids)
        prefilled = tick()
        retrieval = self._retrieval(m, ids)
        gate = CostGate(s.rho, s.min_drafted) if m.gate == 'cost' else AlwaysSkip() if m.gate else None
        indexed = tick()
        context, generated, rounds = list(ids), [], []
        while len(generated) < max_new_tokens:
            length, remaining = len(context), max_new_tokens - len(generated)
            tree = FrozenTree((pending,), (-1,))
            row = dict(route=mode, match_width=None, gate=None, retrieval={}, native_nodes=0, host_calls=0,
                       synced_tokens=0, gate_ns=0, sync_ns=0, draft_ns=0, merge_ns=0)
            drafting = m.draft and remaining > 1

            # 1. Gate. A root match can stand in for the draft.
            if drafting and gate:
                t = perf_counter_ns()
                retrieved, row['match_width'] = retrieval.root_chain(pending, remaining, s.min_match)
                if retrieved is not None:
                    skip, row['gate'] = gate.decide()
                    row['gate']['skip'] = skip
                    if skip:
                        tree, row['route'], drafting = retrieved, 'retrieved_chain', False
                row['gate_ns'] = perf_counter_ns() - t

            if drafting:
                # 2. Draft with the unchanged host.
                t = tick()
                row['synced_tokens'] = host.sync(context, pending)
                synced = tick()
                tree, scores, row['host_calls'] = host.draft(context, pending, remaining)
                row.update(sync_ns=synced - t, draft_ns=tick() - synced, native_nodes=len(tree.tokens))
                # 3, 4. Query along the draft, merge and allocate.
                if m.merge:
                    t = perf_counter_ns()
                    tree, row['retrieval'] = retrieval.propose(tree, scores, s.budget, remaining)
                    row['merge_ns'] = perf_counter_ns() - t

            # 5. Verify in one target forward and commit the accepted path.
            t = tick()
            next_tokens, features = host.verify(tree)
            path, _ = tree.greedy_path(next_tokens)
            path = path[:remaining]
            for j, node in enumerate(path):
                if tree.tokens[node] in host.stops:
                    path = path[:j + 1]
                    break
            committed = [tree.tokens[node] for node in path]
            pending = next_tokens[path[-1]]
            verified = tick()
            host.commit(length, path, features)
            if retrieval:
                retrieval.commit(committed)
            finished = tick()
            if host.committed_length() != length + len(path):
                raise RuntimeError('target KV cache and committed prefix differ')
            row.update(verify_ns=verified - t, commit_ns=finished - verified)
            if drafting and gate:
                gate.observe(row['sync_ns'] + row['draft_ns'], row['verify_ns'])
            row.update(committed=committed, path=path, verified_nodes=len(tree.tokens),
                       accepted_source_only=sorted(set(path) & set(row['retrieval'].get('source_only_nodes', []))))
            if trace:
                row.update(tree_tokens=tree.tokens, tree_parents=tree.parents)
            rounds.append(row)
            context.extend(committed)
            generated.extend(committed)
            if generated[-1] in host.stops:
                break
        return dict(tokens=generated, stop='eos' if generated[-1] in host.stops else 'max_new_tokens',
                    rounds=rounds, prefill_ns=prefilled - started, index_ns=indexed - prefilled,
                    engine_ns=tick() - started, numerical_backend=host.numerical_backend)
