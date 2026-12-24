"""Host integrations. A host is an existing speculative decoder with its drafter and verifier.

The decoding loop needs the following from it:

    begin(drafting)                    reset for a request, `drafting` is False for AR
    prefill(ids)                       fill the target cache, return the pending root
    sync(context, pending)             bring the drafter up to date with the committed prefix
    draft(context, pending, remaining) -> tree, cumulative log-probability per node, forwards
    verify(tree)                       -> the target's argmax at every node, drafter features
    commit(length, path, features)     keep the accepted path in the target cache
    committed_length(), stops, capacity, device, tokenizer, numerical_backend
"""
HOSTS = ('eagle3', 'sps', 'swift', 'dflash', 'caddtree')
TARGETS = ('llama', 'qwen')


def load_host(target, host, target_path, drafter_path, settings, capacity=16384):
    """Load `host` for `target` from local weight directories. SWIFT has no separate drafter."""
    if target not in TARGETS or host not in HOSTS:
        raise ValueError(f'unknown target or host: {target}, {host}')
    if (drafter_path is None) != (host == 'swift'):
        raise ValueError('every host except SWIFT needs a drafter directory')
    if host in ('dflash', 'caddtree'):
        from .block_hosts import BlockHost
        return BlockHost(target, host, target_path, drafter_path, capacity, settings.budget)
    from .tree_hosts import EagleHost, SpsHost, SwiftHost
    if host == 'eagle3':
        return EagleHost(target, target_path, drafter_path, capacity, settings.budget)
    if host == 'sps':
        return SpsHost(target, target_path, drafter_path, capacity, settings.budget, settings.sps_chain)
    return SwiftHost(target, target_path, capacity, settings.budget)
