# Third-party notices

The runtime builds on Spec-Bench and its EAGLE-based tree verifier, together
with the official CaDDTree planner. Original source headers are preserved.

| Component | Included code | License |
| --- | --- | --- |
| Spec-Bench | Runtime foundations and adaptations, and the dynamic suffix automaton of SAM-Decoding (`model/samd/sam/dyn_sam.py`), used by the SAM lookup control | [Apache 2.0](third_party/Spec-Bench/LICENSE) |
| EAGLE | Pinned verifier and drafter package, revision `cb7e084`. `cnets.py` and `ea_model.py` are modified, as noted at the top of each file. `runtime/model/draft_tree_decoding/_expansion.py` is derived from it | [Original license](third_party/EAGLE/LICENSE) |
| CaDDTree | Official planner snapshots for both models | [Llama snapshot](third_party/CaDDTree/llama/LICENSE), [Qwen snapshot](third_party/CaDDTree/qwen/LICENSE) |
| SWIFT | The function that sets the branch widths of a draft, `third_party/SWIFT/swift_choices.py` | [Apache 2.0](third_party/SWIFT/LICENSE) |

Model weights, tokenizers, DFlash model implementations, and Python dependencies
remain subject to their respective upstream terms and are not included here.
The code written for DraftBridge is licensed under [Apache 2.0](LICENSE).
