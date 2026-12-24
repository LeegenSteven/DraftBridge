# DraftBridge

Code for *DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding*.

DraftBridge adds context retrieval to an existing speculative decoder, the *host*. In each round it
queries the prompt and the committed output at prefixes of the host's draft, merges the retrieved
continuations with the draft into one tree, and has the host's verifier check that tree in one target
forward. Before drafting, a cost-aware gate can send a retrieved continuation in place of the draft.
There is nothing to train, and the output is the target's own greedy output.

The repository covers five hosts (EAGLE-3, an independent draft model called SpS, SWIFT, DFlash and
CaDDTree) on two targets (Llama-3.1-8B-Instruct and Qwen3-8B).

## Code map

| Part | File |
| --- | --- |
| Exact index over the prompt and the committed output | `draftbridge/trigram_index.py` |
| Queries along the draft, shared-prefix merge, node allocation | `draftbridge/bridge.py` |
| Cost-aware gate | `draftbridge/gate.py` |
| Decoding loop shared by all hosts and modes | `draftbridge/decoding.py` |
| Host integrations and the interface a new host implements | `draftbridge/hosts/` |
| Retrieval-swap controls (PLD lookup, SAM lookup) | `draftbridge/lookups.py` |
| Default settings of the method and the hosts | `configs/` |
| Workload preparation and timed evaluation | `evaluation/` |
| Verification kernels and the DFlash backends | `runtime/` |

## Default settings

All hosts and both targets share `configs/draftbridge.json`.

| Setting | Key | Default |
| --- | --- | --- |
| Query widths *W* | `widths` | 8, 6, 4 tokens |
| Positions kept per query | `occurrences` | 8 |
| Continuation cap λ | `tail` | 39 for code reuse, 5 for general generation |
| Verification budget *B* | `budget` | 60 nodes, including the root |
| Mass floor θ | `theta` | 0.05 |
| Gate: shortest root match *g* | `gate.min_match` | 6 tokens |
| Gate: drafting time over verification time ρ | `gate.rho` | 0.5 |
| Gate: rounds drafted before one can be skipped *m* | `gate.min_drafted` | 3 |

`gate.min_match` applies to the query before drafting only. Queries along the draft always try all
three widths. Qwen3-8B on HumanEvalFix uses λ = 20 (`tail_by_dataset`). To try other values, copy the
file and pass it with `--config`.

## Setup

Linux with one NVIDIA GPU. The code was run on an A100 80GB with PyTorch 2.6.0. The verification
kernels are pinned to Triton 3.2.0.

| Hosts | Python | Packages |
| --- | --- | --- |
| EAGLE-3, SpS and SWIFT on both targets, DFlash and CaDDTree on Llama | 3.11 or 3.12 | `requirements-llama.txt` |
| DFlash and CaDDTree on Qwen3 | 3.11 | `requirements-qwen.txt` |

Weights are read from local directories and are not part of this repository.

| Host | Drafter for Llama-3.1-8B-Instruct | Drafter for Qwen3-8B |
| --- | --- | --- |
| EAGLE-3 | `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` | `AngelSlim/Qwen3-8B_eagle3` |
| SpS | `meta-llama/Llama-3.2-1B-Instruct` | `Qwen/Qwen3-0.6B` |
| SWIFT | none, the target skips layers | none |
| DFlash, CaDDTree | `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` | `z-lab/Qwen3-8B-DFlash-b16` |

The DFlash drafters ship their own model code, which is loaded with `trust_remote_code=True`. Review
it before use.

## Decode one prompt

```bash
python scripts/run_request.py --target llama --host eagle3 \
  --target-path /models/Llama-3.1-8B-Instruct \
  --drafter-path /models/EAGLE3-LLaMA3.1-Instruct-8B \
  --prompt-file prompt.txt --workload code --modes native,draftbridge
```

`--workload code` suits edits and repairs, `--workload general` everything else. The hosts are
`eagle3`, `sps`, `swift`, `dflash` and `caddtree`.

## Evaluate

Write the question files from the public data sets (this step needs `pyarrow`), then time one target,
host and workload per run:

```bash
python -m evaluation.prepare canitedit --source canitedit-test.parquet --out data/canitedit.jsonl

python -m evaluation.run --target llama --host eagle3 --dataset canitedit \
  --questions data/canitedit.jsonl \
  --target-path /models/Llama-3.1-8B-Instruct \
  --drafter-path /models/EAGLE3-LLaMA3.1-Instruct-8B \
  --out outputs/llama-eagle3-canitedit
```

`evaluation/prepare.py` lists the sources and revisions of CanItEdit, HumanEvalFix and Spec-Bench. Add
`--limit 2 --max-new-tokens 32` for a trial run. `--modes` selects from:

| Mode | Meaning |
| --- | --- |
| `ar` | Autoregressive decoding on the host's backend, the reference of every run |
| `native` | The unchanged host |
| `draftbridge` | DraftBridge |
| `root` | Component study: a root match replaces the draft, no merge |
| `fixed` | Component study: queries along the draft and merge, no gate and no mass floor |
| `no_gate`, `always_skip` | Gate policies: always draft, or skip the draft on every root match |
| `pld_lookup`, `sam_lookup` | Controls: the host loop with the retrieval of PLD or SAM-Decoding |

Each run stops if any mode returns other tokens than `ar`. It writes the settings, one trace per
request and mode, `per_request.csv` and `summary.json`.

Two properties to keep in mind:

- Verification uses fixed-arithmetic BF16 kernels, so a token is computed the same way alone and inside
  a tree. AR on these kernels is the reference, and it can differ from the default kernels of Hugging
  Face Transformers.
- The gate compares measured times. The number of skipped drafts can therefore change with the GPU and
  its load, while the output cannot. The cost model of CaDDTree in `configs/dflash_*.json` was fitted on
  an A100 80GB.

## Checks without a GPU

```bash
python -m unittest discover -s tests
python scripts/check_source.py
```

The first command tests the index against a scan, the gate, the merge, and the decoding loop with a
synthetic target. The second checks the files that were copied unchanged against the hashes in
`SOURCE_MANIFEST.json`.

## License

DraftBridge is released under the [Apache License 2.0](LICENSE). The bundled code of Spec-Bench, EAGLE,
CaDDTree and SWIFT keeps its own licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
