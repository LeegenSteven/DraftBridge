"""Exact queries along the host's draft, shared-prefix merge and budgeted allocation."""
from collections import Counter, defaultdict
import heapq
import math
from time import perf_counter_ns

from model.draft_tree_decoding.tree import FrozenTree
from model.ngram_dflash_ablation.types import SourceSpan

from .trigram_index import ExactTrigramIndex


def chain(root, tail):
    """The tree that holds one path: the pending root followed by `tail`."""
    return FrozenTree((root, *tail), tuple(range(-1, len(tail))))


class DraftBridge:
    """Retrieval state of one request. The source is the prompt plus the output committed so far."""

    def __init__(self, prompt, *, widths, occurrences, tail, theta):
        self.widths = tuple(sorted(widths, reverse=True))
        self.tail, self.theta = tail, theta
        self.index = ExactTrigramIndex((SourceSpan('request', tuple(prompt)),),
                                       ngram_sizes=self.widths, max_occurrences_per_query=occurrences)

    def commit(self, tokens):
        self.index.append_to_last_span(tokens)

    def _continuations(self, context, limit, min_match=0):
        """What follows the earlier occurrences of the longest matching suffix of `context`."""
        source = self.index.source_spans[0].token_ids
        for width in self.widths:
            if width < min_match or len(context) < width:
                continue
            tails = []
            for hit in self.index.lookup(context[-width:]).occurrences:
                start = hit.match_start + width
                tail = source[start:start + min(self.tail, limit)]
                if tail:
                    tails.append(tail)
            if tails:
                return tails, width
        return [], None

    def root_chain(self, pending, remaining, min_match):
        """Query the pending root before drafting.

        On a match of at least `min_match` tokens, return the chain of the continuation with the
        most occurrences and the matched width. Otherwise return (None, None).
        """
        source = self.index.source_spans[0].token_ids
        context = source[-max(self.widths):] + (pending,)
        tails, width = self._continuations(context, remaining - 1, min_match)
        if not tails:
            return None, None
        votes = Counter(tails)
        return chain(pending, min(votes, key=lambda t: (-votes[t], -len(t), t))), width

    def propose(self, tree, scores, budget, remaining):
        """Merge retrieved continuations into the host's draft `tree`.

        `scores` holds the cumulative log-probability of every node. Returns the tree to verify,
        which is `tree` itself when no retrieved node is selected, and a record of the queries.
        """
        paths, neural = [], {}
        children = tree.children()
        for i, (token, parent) in enumerate(zip(tree.tokens, tree.parents)):
            paths.append((*(paths[parent] if i else ()), token))
            if i:
                neural[paths[i]] = math.exp(min(0., scores[i] - scores[parent]))

        # Query the root and every deeper anchor on the draft's highest-scoring path.
        source = self.index.source_spans[0].token_ids
        counts = Counter()
        probed, hits, query_ns = [], [], [0, 0]
        node = 0
        while True:
            started = perf_counter_ns()
            anchor = paths[node]
            probed.append(len(anchor) - 1)
            tails, _ = self._continuations(source[-max(self.widths):] + anchor, remaining - len(anchor))
            if tails:
                hits.append(len(anchor) - 1)
            for tail in tails:
                path = anchor
                for token in tail:
                    path = (*path, token)
                    counts[path] += 1
            query_ns[int(node != 0)] += perf_counter_ns() - started
            if not children[node] or len(anchor) + 1 >= remaining:
                break
            node = max(children[node], key=scores.__getitem__)
        record = dict(query_ns=query_ns, probed_depths=probed, hit_depths=hits, source_only_nodes=[], pruned=False)
        if not counts.keys() - set(paths):
            return tree, record

        # One trie holds both sets of paths. An edge scores the mean of the experts that have
        # support at its parent, and a node's mass is the product of the scores above it.
        root = paths[0]
        outgoing = defaultdict(list)
        for path in sorted(set(paths[1:]) | counts.keys()):
            outgoing[path[:-1]].append(path)
        selected, positions, frontier = [root], {root: 0}, []

        def enqueue(parent, mass):
            edges = outgoing[parent]
            votes = sum(counts[p] for p in edges)
            neural_total = sum(neural.get(p, 0.) for p in edges)
            experts = int(bool(votes)) + int(bool(neural_total))
            for p in edges:
                score = neural.get(p, 0.) / max(1., neural_total)
                if votes:
                    score += counts[p] / votes
                heapq.heappush(frontier, (-mass * score / experts, p))

        enqueue(root, 1.)
        while frontier and len(selected) < budget:
            negative_mass, path = heapq.heappop(frontier)
            # Mass does not increase along the queue, so the first node below the floor ends it.
            if self.theta and -negative_mass < self.theta:
                record['pruned'] = True
                break
            positions[path] = len(selected)
            selected.append(path)
            enqueue(path, -negative_mass)
        drafted = set(paths)
        record['source_only_nodes'] = [i for i, p in enumerate(selected) if p not in drafted]
        if not record['source_only_nodes']:
            return tree, record
        return FrozenTree(tuple(p[-1] for p in selected),
                          tuple(positions[p[:-1]] if i else -1 for i, p in enumerate(selected))), record
