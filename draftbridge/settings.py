"""Method settings. One file, configs/draftbridge.json, serves every host and both targets."""
from dataclasses import dataclass
import json
from pathlib import Path

from . import ROOT

DEFAULTS = ROOT / 'configs/draftbridge.json'


@dataclass(frozen=True)
class Settings:
    widths: tuple           # W: query widths in tokens, tried from long to short
    occurrences: int        # positions kept per query
    tail: int               # lambda: longest retrieved continuation
    budget: int             # B: nodes sent to verification, including the root
    theta: float            # mass floor of the allocation, 0 disables it
    min_match: int          # g: shortest root match that can replace a draft
    rho: float              # drafting time over verification time from which a draft is skipped
    min_drafted: int        # m: rounds drafted in a request before one can be skipped
    sps_chain: int          # draft length of the SpS host
    pld_lookup: dict        # retrieval-swap control: PLD's rule
    sam_lookup: dict        # retrieval-swap control: SAM-Decoding's rule


def load_settings(target, workload, path=DEFAULTS, tail=None):
    """Settings for `target` ('llama' or 'qwen') and a data set or a workload type.

    The continuation cap depends on the workload type, 'code' for code reuse and 'general' for
    general generation. `tail` overrides it.
    """
    raw = json.loads(Path(path).read_text())
    kind = raw['datasets'].get(workload, workload)
    if kind not in raw['tail']:
        raise ValueError(f'unknown workload {workload!r}')
    if tail is None:
        tail = raw['tail_by_dataset'].get(f'{target}/{workload}', raw['tail'][kind])
    if not 1 <= tail < raw['budget']:
        raise ValueError('the continuation cap must fit into the node budget')
    sam = raw['sam_lookup']
    return Settings(widths=tuple(raw['widths']), occurrences=raw['occurrences'], tail=tail,
                    budget=raw['budget'], theta=raw['theta'], sps_chain=raw['sps_chain'][target],
                    pld_lookup=dict(raw['pld_lookup']),
                    sam_lookup=dict(min_match=sam['min_match'], length=sam['length'][kind]), **raw['gate'])
