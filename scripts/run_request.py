"""Decode one prompt with a host, with and without DraftBridge."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draftbridge.hosts import HOSTS, TARGETS, load_host  # noqa: E402
from draftbridge.settings import DEFAULTS, load_settings  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', choices=TARGETS, required=True)
    p.add_argument('--host', choices=HOSTS, required=True)
    p.add_argument('--target-path', required=True, help='Directory of the target weights')
    p.add_argument('--drafter-path', help='Directory of the drafter weights, not used by SWIFT')
    p.add_argument('--prompt-file', type=Path, required=True, help='UTF-8 text of one user message')
    p.add_argument('--workload', choices=['code', 'general'], default='code',
                   help='Preset of the continuation cap: code for edits and repairs, general otherwise')
    p.add_argument('--modes', default='native,draftbridge')
    p.add_argument('--max-new-tokens', type=int, default=1024)
    p.add_argument('--config', type=Path, default=DEFAULTS)
    args = p.parse_args()

    from draftbridge.decoding import MODES, Decoder, tick
    modes = args.modes.split(',')
    if not set(modes) <= set(MODES):
        p.error(f'--modes takes {", ".join(MODES)}')
    settings = load_settings(args.target, args.workload, args.config)
    host = load_host(args.target, args.host, args.target_path, args.drafter_path, settings)
    template = {'enable_thinking': False} if args.target == 'qwen' else {}
    ids = host.tokenizer.apply_chat_template([dict(role='user', content=args.prompt_file.read_text(encoding='utf-8'))],
                                             tokenize=True, add_generation_prompt=True, **template)
    decoder = Decoder(host, settings)
    for mode in modes:
        decoder.generate(ids, 8, mode)  # warm-up
    for mode in modes:
        started = tick()
        result = decoder.generate(ids, args.max_new_tokens, mode)
        seconds = (tick() - started) / 1e9
        n, rounds = len(result['tokens']), len(result['rounds'])
        print(f'[{mode}] {n} tokens in {seconds:.2f} s, {n / seconds:.1f} tokens/s, {n / rounds:.2f} tokens per round',
              file=sys.stderr)
    print(host.tokenizer.decode(result['tokens'], skip_special_tokens=True))


if __name__ == '__main__':
    main()
