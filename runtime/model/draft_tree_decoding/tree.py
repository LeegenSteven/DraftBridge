from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FrozenTree:
    tokens: tuple[int, ...]
    parents: tuple[int, ...]

    def __post_init__(self):
        if not self.tokens or len(self.tokens) != len(self.parents) or self.parents[0] != -1:
            raise ValueError('A tree needs exactly one root at index zero')
        seen = set()
        for i, (token, parent) in enumerate(zip(self.tokens, self.parents)):
            if token < 0 or (i and not 0 <= parent < i):
                raise ValueError('Invalid token or non-topological parent')
            if (parent, token) in seen:
                raise ValueError('Duplicate sibling token')
            seen.add((parent, token))

    def children(self):
        result = [[] for _ in self.tokens]
        for i, p in enumerate(self.parents[1:], 1):
            result[p].append(i)
        return result

    def depths(self):
        result = [0]
        for p in self.parents[1:]:
            result.append(result[p] + 1)
        return result

    def view(self, root=0, budget=60, max_depth=None, preferred_path=()):
        if not 0 <= root < len(self.tokens) or budget < 1:
            raise ValueError('Invalid tree view')
        children = self.children()
        queue, chosen, depths = deque([(root, 0)]), [], {}
        if root in preferred_path:
            preferred = preferred_path[preferred_path.index(root):]
            for depth, node in enumerate(preferred):
                if len(chosen) >= budget or (max_depth is not None and depth > max_depth):
                    break
                if depth and self.parents[node] != chosen[-1]:
                    raise ValueError('Preferred path is not connected')
                chosen.append(node)
                depths[node] = depth
        while queue and len(chosen) < budget:
            node, depth = queue.popleft()
            if node not in depths:
                chosen.append(node)
                depths[node] = depth
            if max_depth is None or depth < max_depth:
                queue.extend((c, depth + 1) for c in children[node])
        mapping = {old: i for i, old in enumerate(chosen)}
        tree = FrozenTree(tuple(self.tokens[i] for i in chosen),
                          tuple(-1 if i == root else mapping[self.parents[i]] for i in chosen))
        return tree, tuple(chosen)

    def merge_history(self, historical, side_budget, capacity=60, attach_node=0):
        """Keep every main-chain node. Add ancestor-closed historical nodes only.

        Returns new tree, main-node flags, and original historical node mapping.
        Overlapping nodes carry both provenances without consuming side budget.
        """
        if (not 0 <= attach_node < len(self.tokens) or
                self.tokens[attach_node] != historical.tokens[0] or
                len(self.tokens) > capacity or side_budget < 0):
            raise ValueError('Invalid shared-root merge or budget')
        tokens, parents = list(self.tokens), list(self.parents)
        edges = {(p, t):i for i,(p,t) in enumerate(zip(parents,tokens))}
        main = [True]*len(tokens)
        old_nodes = [None]*len(tokens)
        remap = {0:attach_node}
        old_nodes[attach_node] = 0
        added = 0
        for old in range(1, len(historical.tokens)):
            parent = remap.get(historical.parents[old])
            if parent is None:
                continue
            key = (parent, historical.tokens[old])
            new = edges.get(key)
            if new is None:
                if added >= side_budget or len(tokens) >= capacity:
                    continue
                new = len(tokens)
                edges[key] = new
                tokens.append(key[1]); parents.append(parent)
                main.append(False); old_nodes.append(None)
                added += 1
            remap[old] = new
            old_nodes[new] = old
        return FrozenTree(tuple(tokens), tuple(parents)), tuple(main), tuple(old_nodes)

    def path_only(self, path):
        return FrozenTree(tuple(self.tokens[i] for i in path), tuple(range(-1, len(path)-1)))

    def buffers(self, device):
        import torch
        n = len(self.tokens)
        mask = torch.eye(n, dtype=torch.bool)
        paths = []
        child = self.children()
        for i in range(1, n):
            mask[i] |= mask[self.parents[i]]
        for i in range(n):
            if not child[i]:
                path, p = [], i
                while p >= 0:
                    path.append(p)
                    p = self.parents[p]
                paths.append(path[::-1])
        width = max(map(len, paths))
        retrieve = [p + [-1]*(width-len(p)) for p in paths]
        return (torch.tensor([self.tokens], device=device),
                mask.float()[None, None].to(device),
                torch.tensor(self.depths(), device=device),
                torch.tensor(retrieve, device=device))

    def greedy_path(self, next_tokens):
        """Root was selected before this forward; each child uses its parent's logits."""
        children, path = self.children(), [0]
        while True:
            token = int(next_tokens[path[-1]])
            found = next((i for i in children[path[-1]] if self.tokens[i] == token), None)
            if found is None:
                return path, token
            path.append(found)
