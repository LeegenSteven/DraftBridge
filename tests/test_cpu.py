"""CPU checks. No GPU, no weights: python -m unittest discover -s tests"""
import itertools
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from draftbridge import decoding
from draftbridge.bridge import DraftBridge, FrozenTree, chain
from draftbridge.gate import CostGate
from draftbridge.settings import load_settings
from draftbridge.trigram_index import ExactTrigramIndex
from model.ngram_dflash_ablation.types import SourceSpan

VOCAB = 400


class Clock:
    """Stands in for the wall clock, so gate decisions follow from the costs of the fake host."""
    now = 0

    def __call__(self):
        return Clock.now


def make_text(rng, n):
    """Random text that repeats earlier spans, like an edited file."""
    bigram = [rng.sample(range(1, VOCAB), 7) for _ in range(VOCAB)]
    text = [rng.randrange(1, VOCAB)]
    while len(text) < n:
        if len(text) > 40 and rng.random() < 0.35:
            start = rng.randrange(0, len(text) - 20)
            text += text[start:start + rng.randrange(8, 70)]
        else:
            for _ in range(rng.randrange(3, 20)):
                text.append(bigram[text[-1]][rng.randrange(7)] if rng.random() < 0.8 else rng.randrange(1, VOCAB))
    return text[:n]


class FakeHost:
    """A deterministic target that continues `text` and a chain drafter that is wrong now and then."""
    stops, capacity, numerical_backend = frozenset(), 10 ** 6, 'fake'

    def __init__(self, text, draft_cost, verify_cost, block=9):
        self.text, self.draft_cost, self.verify_cost, self.block = text, draft_cost, verify_cost, block

    def next(self, context):
        n = len(context)
        if n < len(self.text) and context == self.text[:n]:
            return self.text[n]
        return (context[-1] * 31 + n) % (VOCAB - 1) + 1

    def begin(self, drafting):
        self.drafts = 0

    def prefill(self, ids):
        self.context = list(ids)
        return self.next(self.context)

    def sync(self, context, pending):
        assert context == self.context
        return 0

    def draft(self, context, pending, remaining):
        self.drafts += 1
        Clock.now += self.draft_cost
        tail, scores, seen = [], [0.], context + [pending]
        for _ in range(min(self.block, remaining - 1)):
            token = self.next(seen)
            if len(seen) % 5 == 0:
                token = token % (VOCAB - 1) + 1
            tail.append(token)
            scores.append(scores[-1] - 0.1)
            seen.append(token)
        return chain(pending, tail), scores, 1

    def verify(self, tree):
        Clock.now += self.verify_cost
        paths = []
        for token, parent in zip(tree.tokens, tree.parents):
            paths.append((self.context if parent < 0 else paths[parent]) + [token])
        self.tree = tree
        return [self.next(path) for path in paths], None

    def commit(self, length, path, features):
        assert length == len(self.context)
        self.context += [self.tree.tokens[node] for node in path]

    def committed_length(self):
        return len(self.context)


class IndexTests(unittest.TestCase):
    def test_lookup_equals_a_scan_across_the_prompt_output_boundary(self):
        rng = random.Random(1234)
        prompt = tuple([1, 2, 3, 4] * 12 + [rng.randrange(5) for _ in range(80)])
        index = ExactTrigramIndex((SourceSpan('request', prompt),), ngram_sizes=(8, 6, 4), max_occurrences_per_query=8)
        source = list(prompt)
        for appended in ([], [1], [2, 3], [4, 1, 2, 3, 4], [rng.randrange(5) for _ in range(40)]):
            index.append_to_last_span(appended)
            source.extend(appended)
            for n in (8, 6, 4):
                queries = {(99,) * n} | {tuple(source[i:i + n]) for i in range(len(source) - n + 1)}
                for query in queries:
                    expected = [i for i in range(len(source) - n + 1) if tuple(source[i:i + n]) == query]
                    got = index.lookup(query)
                    self.assertEqual(got.total_occurrence_count, len(expected))
                    self.assertEqual([o.match_start for o in got.occurrences], expected[:8])


class GateTests(unittest.TestCase):
    def test_defaults(self):
        for target, workload, tail in (('llama', 'canitedit', 39), ('llama', 'humanevalfix', 39), ('llama', 'specbench', 5),
                                       ('qwen', 'canitedit', 39), ('qwen', 'humanevalfix', 20), ('qwen', 'specbench', 5),
                                       ('llama', 'code', 39), ('qwen', 'general', 5)):
            s = load_settings(target, workload)
            self.assertEqual((s.min_match, s.rho, s.min_drafted), (6, 0.5, 3))
            self.assertEqual((s.budget, s.theta, s.widths, s.occurrences), (60, 0.05, (8, 6, 4), 8))
            self.assertEqual((s.tail, s.sps_chain), (tail, {'llama': 9, 'qwen': 5}[target]))

    def test_root_match_opens_the_gate_from_six_tokens(self):
        s = load_settings('llama', 'code')
        for width in (3, 4, 5, 6, 7, 8, 9):
            prompt = list(range(1, width + 1)) + [91, 92, 93, 94] + list(range(1, width))
            bridge = DraftBridge(prompt, widths=s.widths, occurrences=s.occurrences, tail=s.tail, theta=s.theta)
            retrieved, matched = bridge.root_chain(width, 60, s.min_match)
            if width < 6:
                self.assertEqual((retrieved, matched), (None, None))
            else:
                self.assertEqual(matched, 6 if width < 8 else 8)
                self.assertEqual(retrieved.tokens[:3], (width, 91, 92))
            # Queries after drafting keep their own widths and still use a four-token match.
            root = FrozenTree((width,), (-1,))
            tree, record = bridge.propose(root, [0.], s.budget, 60)
            self.assertEqual(record['hit_depths'], [0] if width >= 4 else [])
            self.assertEqual(tree.tokens[:2], (width, 91) if width >= 4 else (width,))

    def test_decision_compares_median_times(self):
        gate = CostGate(0.5, 3)
        for draft, verify in ((5, 10), (100, 10)):
            gate.observe(draft, verify)
            self.assertEqual(gate.decide(), (False, dict(reason='warmup')))
        gate.observe(4, 10)
        self.assertEqual(gate.decide(), (True, dict(reason='ratio', ratio=0.5)))
        gate.observe(4, 10)
        self.assertFalse(gate.decide()[0])


class MergeTests(unittest.TestCase):
    def bridge(self, prompt, **options):
        return DraftBridge(prompt, **{**dict(widths=(8, 6, 4), occurrences=8, tail=39, theta=0.05), **options})

    def test_tree_is_connected_and_within_the_budget(self):
        rng = random.Random(7)
        for budget, theta in itertools.product((8, 60), (0., 0.05)):
            for _ in range(40):
                text = make_text(rng, 400)
                bridge = self.bridge(text[:300], theta=theta)
                draft = chain(text[300], text[301:301 + rng.randrange(0, 7)])
                scores = [-0.1 * i for i in range(len(draft.tokens))]
                tree, record = bridge.propose(draft, scores, budget, rng.randrange(2, 90))
                self.assertLessEqual(len(tree.tokens), budget)  # FrozenTree itself checks parents and siblings
                self.assertEqual(tree.tokens[0], draft.tokens[0])
                if not record['source_only_nodes']:
                    self.assertIs(tree, draft)

    def test_a_deeper_anchor_finds_what_the_root_cannot(self):
        prompt = [1, 2, 3, 4, 5, 60, 61, 62] + [9, 8, 7, 1]
        bridge = self.bridge(prompt)
        self.assertEqual(bridge.root_chain(2, 40, 4), (None, None))
        tree, record = bridge.propose(chain(2, (3, 4)), [0., -.1, -.2], 60, 40)
        self.assertEqual(record['hit_depths'], [2])
        self.assertEqual(tree.tokens, (2, 3, 4, 5, 60, 61, 62) + tree.tokens[7:])

    def test_equal_experts_share_the_mass(self):
        # The host predicts 50 with certainty, the context continues with 5: one half each.
        bridge = self.bridge([1, 2, 3, 4, 5] + [9, 1, 2, 3], theta=0.5)
        tree, _ = bridge.propose(chain(4, (50,)), [0., 0.], 60, 40)
        self.assertEqual({t for t, parent in zip(tree.tokens, tree.parents) if parent == 0}, {5, 50})
        bridge = self.bridge([1, 2, 3, 4, 5] + [9, 1, 2, 3], theta=0.51)
        draft = chain(4, (50,))
        self.assertIs(bridge.propose(draft, [0., 0.], 60, 40)[0], draft)


class DecodingTests(unittest.TestCase):
    def setUp(self):
        self.saved = decoding.tick, decoding.perf_counter_ns
        decoding.tick = decoding.perf_counter_ns = Clock()

    def tearDown(self):
        decoding.tick, decoding.perf_counter_ns = self.saved

    def test_every_mode_returns_the_tokens_of_ar(self):
        text = make_text(random.Random(4), 900)
        for workload, (draft, verify) in itertools.product(('code', 'general'), ((600, 1000), (100, 1000))):
            host = FakeHost(text, draft, verify)
            decoder = decoding.Decoder(host, load_settings('llama', workload))
            for mode in decoding.MODES:
                out = decoder.generate(text[:300], 500, mode)
                self.assertEqual(out['tokens'], text[300:800], (workload, mode))
                self.assertTrue(all(r['verified_nodes'] <= 60 for r in out['rounds']))
                if mode == 'draftbridge':
                    matched = [r for r in out['rounds'] if r['gate'] and r['gate']['reason'] == 'ratio']
                    self.assertTrue(matched)
                    # Drafting costs 0.6 or 0.1 of a verification, the threshold is 0.5.
                    self.assertEqual({r['gate']['skip'] for r in matched}, {draft == 600})
                    self.assertTrue(all(r['match_width'] >= 6 for r in matched))
                    self.assertEqual(host.drafts, sum(r['host_calls'] for r in out['rounds']))


if __name__ == '__main__':
    unittest.main()
