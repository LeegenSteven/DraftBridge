"""Bounded KV storage compatible with the frozen verifier/commit contract."""
import torch


class KVView:
    def __init__(self, data, length):
        self.data, self.length = data, length

    @property
    def shape(self):
        shape = list(self.data.shape)
        shape[2] = int(self.length.item())
        return torch.Size(shape)

    def cat(self, values, dim=2):
        if dim != 2 or values.shape[:2] != self.data.shape[:2] or values.shape[-1] != self.data.shape[-1]:
            raise ValueError('incompatible KV append')
        start = int(self.length.item())
        end = start + values.shape[2]
        if end > self.data.shape[2]:
            raise ValueError('KV capacity exceeded')
        self.data[:, :, start:end].copy_(values)
        self.length.fill_(end)
        return self.data[:, :, :end]


def allocate(target, capacity):
    cfg = target.config
    parameter = target.model.embed_tokens.weight
    heads = cfg.num_key_value_heads
    dimension = getattr(cfg, 'head_dim', cfg.hidden_size // cfg.num_attention_heads)
    lengths = torch.zeros(2 * cfg.num_hidden_layers, dtype=torch.long, device=parameter.device)
    storage, cache = [], []
    for layer in range(cfg.num_hidden_layers):
        data = parameter.new_empty((2, 1, heads, capacity, dimension))
        storage.append(data)
        cache.append((KVView(data[0], lengths[2 * layer]), KVView(data[1], lengths[2 * layer + 1])))
    return cache, storage, lengths
