"""Write the question files of the three workloads from the public data sets.

  python -m evaluation.prepare canitedit    --source canitedit-test.parquet --out data/canitedit.jsonl
  python -m evaluation.prepare humanevalfix --source humanevalpack-python-test.parquet --out data/humanevalfix.jsonl
  python -m evaluation.prepare specbench    --source Spec-Bench/data/spec_bench/question.jsonl --out data/specbench.jsonl

Sources: nuprl/CanItEdit (test split, revision 3c07f38), bigcode/humanevalpack (python test split,
revision 9a41762) and hemingkx/Spec-Bench. CanItEdit and HumanEvalFix are split by task. The
evaluation part is written by default and `--split development` writes the rest.
"""
import argparse
import hashlib
import json
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. "
    "Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. "
    "Please ensure that your responses are socially unbiased and positive in nature.\n\n"
    "If a question does not make any sense, or is not factually coherent, explain why instead of answering "
    "something not correct. If you don't know the answer to a question, please don't share false information."
)
DATE = '10 Oct 2026'  # fixed, because the Llama template prints a date into the prompt
EDIT_PROMPT = (
    "Edit the Python file below according to the instruction. Return the complete revised Python file only, without "
    "Markdown, a diff, or any explanation. Preserve unchanged code exactly.\n\n"
    "## Code Before\n```python\n{before}\n```\n\n## Instruction\n{instruction}\n\n## Code After\n"
)
FIX_PROMPT = (
    "Fix the bug in `{entry_point}`. Return the complete corrected Python code.\n\n"
    "## Buggy Code\n```python\n{code}\n```\n\n## Tests\n```python\n{tests}\n```"
)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def row(question_id, task, group, turns, max_new_tokens):
    return dict(question_id=question_id, task=task, group=group, turns=turns, max_new_tokens=max_new_tokens,
                system_prompt=SYSTEM_PROMPT, date_string=DATE)


def canitedit(path, split):
    records = parquet(path)
    # 35 of the 105 files are for development: three used in early tests, then by hash.
    fixed = [records[i]['full_name'] for i in (13, 40, 51)]
    rest = sorted((r for r in records if r['full_name'] not in fixed),
                  key=lambda r: sha('egram-canitedit-20260923-v1\0' + str(r['id'])))
    development = set(fixed + [r['full_name'] for r in rest[:35 - len(fixed)]])
    rows = []
    for i, r in enumerate(records):
        if (r['full_name'] in development) != (split == 'development'):
            continue
        for j, kind in enumerate(('descriptive', 'lazy')):
            prompt = EDIT_PROMPT.format(before=r['before'].rstrip('\n'), instruction=r[f'instruction_{kind}'].strip())
            rows.append(row(str(2 * i + j), r['full_name'], r['taxonomy']['change_kind'], [prompt], 3072))
    return rows


def humanevalfix(path, split):
    records = parquet(path)
    development = set(sorted((r['task_id'] for r in records), key=sha)[:40])
    rows = []
    for r in records:
        if (r['task_id'] in development) != (split == 'development'):
            continue
        prompt = FIX_PROMPT.format(entry_point=r['entry_point'], code=r['prompt'] + r['buggy_solution'],
                                   tests=(r.get('test_setup') or '') + r['test'])
        rows.append(row(r['task_id'], r['task_id'], r['bug_type'], [prompt], 3072))
    return rows


def specbench(path, split):
    if split != 'evaluation':
        raise SystemExit('Spec-Bench has no development split')
    groups = ('translation', 'summarization', 'qa', 'math_reasoning', 'rag')
    records = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    return [row(str(r['question_id']), str(r['question_id']),
                r['category'] if r['category'] in groups else 'multi_turn', r['turns'], 1024) for r in records]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', choices=['canitedit', 'humanevalfix', 'specbench'])
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['evaluation', 'development'], default='evaluation')
    args = p.parse_args()
    questions = globals()[args.dataset](args.source, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(json.dumps(q, ensure_ascii=False) + '\n' for q in questions), encoding='utf-8')
    print(f'{len(questions)} questions, {sum(len(q["turns"]) for q in questions)} turns -> {args.out}')
