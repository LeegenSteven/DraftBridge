# Derived from SafeAILab/EAGLE cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b.
# Original license retained at third_party/EAGLE/LICENSE.
# Changes: prefix synchronization removed; input last_hidden/stable_kv supplied;
# parents exported. Candidate scoring, frontier expansion and pruning unchanged.
import torch

@torch.no_grad()
def expand_from_synced(self, last_hidden, pending, prefix_length, with_scores=False):
    hidden_states = last_hidden
    total_tokens, depth, top_k = self.total_tokens, self.depth, self.top_k
    sample_token = pending.reshape(-1).to(last_hidden.device)
    scores_list, parents_list, ss_token = [], [], []
    len_posi = prefix_length
    logits_processor = None
    past_key_values = self.stable_kv
    self.reset()
    # last_headout = head(last_hidden)
    last_headout = self.lm_head(self.norm(last_hidden))

    last_p = self.logsoftmax(last_headout)
    top = torch.topk(last_p, top_k, dim=-1)
    topk_index, topk_p = top.indices, top.values
    scores = topk_p[0]
    scores_list.append(scores[None])
    parents_list.append(torch.zeros(1, dtype=torch.long, device=scores.device))
    if self.config.vocab_size==self.config.draft_vocab_size:
        ss_token.append(topk_index)
        input_ids = topk_index
    else:
        ss_token.append(topk_index+self.d2t[topk_index])
        input_ids = topk_index+self.d2t[topk_index]
    input_hidden = last_hidden[None].repeat(1, top_k, 1)
    tree_mask = self.tree_mask_init
    topk_cs_index = torch.arange(top_k, device=self.embed_tokens.weight.device)

    # 4
    for i in range(depth):
        self.tree_mask = tree_mask
        position_ids = len_posi + self.position_ids
        # with Timer("draft one"):
        out_hidden, past_key_values = self(input_hidden, input_ids=input_ids, past_key_values=past_key_values,
                                           position_ids=position_ids, use_cache=True)
        len_posi += 1

        # with Timer("sort1"):
        bias1 = top_k if i > 0 else 0
        bias2 = max(0, i - 1)
        bias = 1 + top_k ** 2 * bias2 + bias1
        parents = (topk_cs_index + bias)
        parents_list.append(parents)

        last_headout = self.lm_head(self.norm(out_hidden[0]))
        last_p = self.logsoftmax(last_headout)

        top = torch.topk(last_p, top_k, dim=-1)
        topk_index, topk_p = top.indices, top.values

        cu_scores = topk_p + scores[:, None]

        topk_cs = torch.topk(cu_scores.view(-1), top_k, dim=-1)
        topk_cs_index, topk_cs_p = topk_cs.indices, topk_cs.values
        scores = topk_cs_p

        out_ids = topk_cs_index // top_k
        input_hidden = out_hidden[:, out_ids]

        input_ids = topk_index.view(-1)[topk_cs_index][None]

        if self.config.vocab_size == self.config.draft_vocab_size:
            ss_token.append(topk_index)
        else:
            input_ids = input_ids + self.d2t[input_ids]
            ss_token.append(topk_index+self.d2t[topk_index])
        scores_list.append(cu_scores)
        tree_mask = torch.cat((tree_mask[:, :, out_ids], self.tree_mask_init), dim=3)


    scores_list = torch.cat(scores_list, dim=0).view(-1)
    ss_token_list = torch.cat(ss_token, dim=0).view(-1)
    top_scores = torch.topk(scores_list, total_tokens, dim=-1)
    top_scores_index = top_scores.indices
    top_scores_index = torch.sort(top_scores_index).values

    draft_tokens = ss_token_list[top_scores_index]
    draft_tokens = torch.cat((sample_token, draft_tokens), dim=0)

    draft_parents = torch.cat(parents_list, dim=0)[top_scores_index // top_k].long()
    mask_index = torch.searchsorted(top_scores_index, draft_parents - 1, right=False)
    # mask_index[(top_scores_index[mask_index]!=draft_parents - 1)]=-1
    mask_index[draft_parents == 0] = -1
    mask_index = mask_index + 1
    mask_index_list = mask_index.tolist()
    # with Timer("mask"):
    tree_mask = torch.eye(total_tokens + 1).bool()
    tree_mask[:, 0] = True
    for i in range(total_tokens):
        tree_mask[i + 1].add_(tree_mask[mask_index_list[i]])


    tree_position_ids = torch.sum(tree_mask, dim=1) - 1

    tree_mask = tree_mask.float()[None, None]
    draft_tokens = draft_tokens[None]

    if with_scores:
        path_scores = (0., *scores_list[top_scores_index].float().tolist())
    del parents_list, scores_list, ss_token, ss_token_list, draft_parents

    # with Timer("retrieve"):

    max_depth = torch.max(tree_position_ids) + 1
    noleaf_index = torch.unique(mask_index).tolist()
    noleaf_num = len(noleaf_index) - 1
    leaf_num = total_tokens - noleaf_num

    retrieve_indices = torch.zeros(leaf_num, max_depth.item(), dtype=torch.long) - 1
    retrieve_indices = retrieve_indices.tolist()

    rid = 0
    position_ids_list = tree_position_ids.tolist()

    for i in range(total_tokens + 1):
        if i not in noleaf_index:
            cid = i
            depth = position_ids_list[i]
            for j in reversed(range(depth + 1)):
                retrieve_indices[rid][j] = cid
                cid = mask_index_list[cid - 1]
            rid += 1

    if logits_processor is not None:
        maxitem = total_tokens + 5

        def custom_sort(lst):
            # sort_keys=[len(list)]
            sort_keys = []
            for i in range(len(lst)):
                sort_keys.append(lst[i] if lst[i] >= 0 else maxitem)
            return sort_keys

        retrieve_indices = sorted(retrieve_indices, key=custom_sort)

    retrieve_indices = torch.tensor(retrieve_indices, dtype=torch.long)
    parents_export = (-1, *mask_index_list)
    del mask_index, noleaf_index, noleaf_num, leaf_num, max_depth, rid
    tree_position_ids = tree_position_ids.to(hidden_states.device)


    packed = draft_tokens, retrieve_indices, tree_mask, tree_position_ids, parents_export
    return (*packed, path_scores) if with_scores else packed
