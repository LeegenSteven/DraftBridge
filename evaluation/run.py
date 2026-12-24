"""Time one target, host and workload.

All modes decode the same requests in one process, each request once per mode, and the order of
the modes rotates with the request. Every mode must return the tokens and the stop reason of AR
from the same backend, otherwise the run stops at the first difference.

  python -m evaluation.run --target llama --host eagle3 --dataset canitedit \
      --questions data/canitedit.jsonl --target-path /models/Llama-3.1-8B-Instruct \
      --drafter-path /models/EAGLE3-LLaMA3.1-Instruct-8B --out outputs/llama-eagle3-canitedit

The output directory receives manifest.json (settings and environment), traces/ (one file per
request and mode, reused when an interrupted run is started again), per_request.csv and
summary.json.
"""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import torch
import transformers

from draftbridge.decoding import MODES, Decoder, tick
from draftbridge.hosts import HOSTS, TARGETS, load_host
from draftbridge.settings import DEFAULTS, load_settings
from paper.generation import render_question

from .workloads import Workload

DEFAULT_MODES = 'ar,native,draftbridge,pld_lookup,sam_lookup'
SUMS = ('tokens', 'wall_ns', 'rounds', 'nodes', 'skipped_rounds', 'retrieved_accepted', 'draft_ns', 'verify_ns',
        'merge_ns', 'deep_query_ns')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding='utf-8')
    partial.replace(path)


def measure(record):
    rounds = record['result']['rounds']
    return dict(tokens=len(record['result']['tokens']), wall_ns=record['wall_ns'], rounds=len(rounds),
                nodes=sum(r['verified_nodes'] for r in rounds),
                skipped_rounds=sum(r['route'] == 'retrieved_chain' for r in rounds),
                retrieved_accepted=sum(len(r['accepted_source_only']) for r in rounds),
                draft_ns=sum(r['sync_ns'] + r['draft_ns'] for r in rounds),
                verify_ns=sum(r['verify_ns'] for r in rounds), merge_ns=sum(r['merge_ns'] for r in rounds),
                deep_query_ns=sum(r['retrieval'].get('query_ns', (0, 0))[1] for r in rounds))


def check(name, reference, record, budget):
    a, b = reference['result'], record['result']
    if (a['tokens'], a['stop'], reference['input_ids']) != (b['tokens'], b['stop'], record['input_ids']):
        raise RuntimeError(f'{name}: the output differs from AR')
    if any(r['verified_nodes'] > budget for r in b['rounds']):
        raise RuntimeError(f'{name}: a tree exceeds the node budget')


def run(args):
    modes = args.modes.split(',')
    if modes[0] != 'ar' or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise SystemExit(f'--modes starts with ar and takes each of these at most once: {", ".join(MODES)}')
    settings = load_settings(args.target, args.dataset, args.config, args.tail)
    data = Workload(args.questions, args.target)
    manifest = dict(target=args.target, host=args.host, dataset=args.dataset, modes=modes, settings=asdict(settings),
                    questions_sha256=data.sha256, limit=args.limit, max_new_tokens=args.max_new_tokens,
                    weights=dict(target=Path(args.target_path).name, drafter=args.drafter_path and Path(args.drafter_path).name),
                    environment=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                                     transformers=transformers.__version__, gpu=torch.cuda.get_device_name()))
    manifest = json.loads(json.dumps(manifest))
    path = args.out / 'manifest.json'
    if path.is_file() and json.loads(path.read_text()) != manifest:
        raise SystemExit(f'{args.out} holds a run with other settings. Choose another output directory.')
    save(path, manifest)

    host = load_host(args.target, args.host, args.target_path, args.drafter_path, settings)
    decoder, tokenizer = Decoder(host, settings), host.tokenizer
    warmup = tokenizer.apply_chat_template([dict(role='user', content='Reply with Ready.')], tokenize=True,
                                           add_generation_prompt=True, **data.template)
    for mode in modes:
        decoder.generate(warmup, 8, mode)

    totals = {mode: dict.fromkeys(SUMS, 0) for mode in modes}
    rows, turns = [], 0
    questions = range(len(data.rows))
    if args.limit and args.limit < len(questions):
        questions = [i * len(questions) // args.limit for i in range(args.limit)]
    for i in questions:
        history = {mode: [] for mode in modes}
        for turn in range(len(data.rows[i]['turns'])):
            records = {}
            first = (i + turn) % len(modes)
            for mode in modes[first:] + modes[:first]:
                trace = args.out / 'traces' / f'{i:04d}_t{turn}_{mode}.json'
                if trace.is_file():
                    record = json.loads(trace.read_text(encoding='utf-8'))
                else:
                    q = data.question(i, turn, history[mode])
                    limit = min(q['max_new_tokens'], args.max_new_tokens or q['max_new_tokens'])
                    started = tick()
                    ids, _ = render_question(tokenizer, q)
                    result = decoder.generate(ids, limit, mode, trace=True)
                    wall = tick() - started
                    record = dict(question_id=q['question_id'], task=q['task'], group=q['group'], mode=mode,
                                  wall_ns=wall, input_ids=ids, result=result,
                                  text=tokenizer.decode(result['tokens'], skip_special_tokens=True))
                    save(trace, record)
                records[mode] = record
                history[mode].append(record['text'])
            for mode, record in records.items():
                check(f"{record['question_id']} {mode}", records['ar'], record, settings.budget)
                values = measure(record)
                for key, value in values.items():
                    totals[mode][key] += value
                rows.append(dict(question_id=record['question_id'], task=record['task'], group=record['group'],
                                 mode=mode, stop=record['result']['stop'], **values))
            turns += 1
            print('equal to AR:', records['ar']['question_id'], len(records['ar']['result']['tokens']), 'tokens', flush=True)

    with (args.out / 'per_request.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for mode, t in totals.items():
        t.update(tokens_per_second=t['tokens'] * 1e9 / t['wall_ns'], tau=t['tokens'] / t['rounds'],
                 speedup_vs_ar=totals['ar']['wall_ns'] / t['wall_ns'])
        if 'native' in totals:
            t['speedup_vs_native'] = totals['native']['wall_ns'] / t['wall_ns']
    save(args.out / 'summary.json', dict(turns=turns, output_equal_to_ar=True, totals=totals))
    print(f'{"mode":12s} {"seconds":>9s} {"tau":>7s} {"vs AR":>7s}')
    for mode, t in totals.items():
        print(f'{mode:12s} {t["wall_ns"] / 1e9:9.1f} {t["tau"]:7.3f} {t["speedup_vs_ar"]:7.3f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--target', choices=TARGETS, required=True)
    p.add_argument('--host', choices=HOSTS, required=True)
    p.add_argument('--dataset', choices=['canitedit', 'humanevalfix', 'specbench'], required=True)
    p.add_argument('--questions', type=Path, required=True, help='File written by evaluation/prepare.py')
    p.add_argument('--target-path', required=True)
    p.add_argument('--drafter-path', help='Not used by SWIFT')
    p.add_argument('--modes', default=DEFAULT_MODES, help=f'Default: {DEFAULT_MODES}')
    p.add_argument('--config', type=Path, default=DEFAULTS)
    p.add_argument('--tail', type=int, help='Continuation cap, instead of the preset of the data set')
    p.add_argument('--limit', type=int, default=0, help='Evenly spaced questions, 0 = all')
    p.add_argument('--max-new-tokens', type=int, default=0, help='Lower output cap for a trial run')
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
