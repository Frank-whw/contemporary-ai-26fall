"""Batched greedy decoding and batched beam search with GNMT length penalty."""

import torch

from data import BOS, EOS, MAX_LEN, PAD, batches, decode


def max_steps(src):
    return min(int(1.5 * src.size(1)) + 10, MAX_LEN)


def strip(row):
    out = []
    for tok in row:
        if tok == EOS:
            break
        if tok not in (PAD, BOS):
            out.append(tok)
    return out


@torch.no_grad()
def greedy(model, src):
    state = model.encode(src)
    prev = torch.full((src.size(0),), BOS, dtype=torch.long, device=src.device)
    done = torch.zeros_like(prev, dtype=torch.bool)
    out = []
    for _ in range(max_steps(src)):
        logits, state = model.step(state, prev)
        prev = logits.argmax(-1).masked_fill(done, PAD)
        out.append(prev)
        done |= prev == EOS
        if done.all():
            break
    return [strip(row) for row in torch.stack(out, 1).tolist()]


@torch.no_grad()
def beam_search(model, src, beam=4, alpha=0.6):
    b, k, device = src.size(0), beam, src.device
    state = model.reorder(model.encode(src), torch.arange(b, device=device).repeat_interleave(k))
    scores = torch.full((b, k), float("-inf"), device=device)
    scores[:, 0] = 0.0
    prev = torch.full((b * k,), BOS, dtype=torch.long, device=device)
    finished = torch.zeros(b, k, dtype=torch.bool, device=device)
    lengths = torch.zeros(b, k, device=device)
    history = torch.empty(b, k, 0, dtype=torch.long, device=device)
    for _ in range(max_steps(src)):
        logits, state = model.step(state, prev)
        logp = logits.float().log_softmax(-1).view(b, k, -1)
        # a finished hypothesis can only be extended by EOS at zero cost, keeping its score fixed
        frozen = torch.full_like(logp[0, 0], float("-inf"))
        frozen[EOS] = 0.0
        logp = torch.where(finished.unsqueeze(-1), frozen, logp)
        top_scores, top_idx = (scores.unsqueeze(-1) + logp).view(b, -1).topk(k, -1)
        origin, token = top_idx // logp.size(-1), top_idx % logp.size(-1)
        flat = (origin + torch.arange(b, device=device).unsqueeze(1) * k).view(-1)
        state = model.reorder(state, flat)
        was_finished = finished.gather(1, origin)
        lengths = lengths.gather(1, origin) + (~was_finished).float()
        history = torch.cat([history.gather(1, origin.unsqueeze(-1).expand_as(history)), token.unsqueeze(-1)], -1)
        scores, prev = top_scores, token.view(-1)
        finished = was_finished | (token == EOS)
        if finished.all():
            break
    penalty = ((5.0 + lengths) / 6.0) ** alpha
    best = (scores / penalty).argmax(-1)
    rows = history[torch.arange(b, device=device), best].tolist()
    return [strip(row) for row in rows]


def translate(model, src, beam=1, alpha=0.0):
    return greedy(model, src) if beam == 1 and alpha == 0.0 else beam_search(model, src, beam, alpha)


def translate_split(model, data, tokenizer, device, beam=1, alpha=0.0, max_tokens=12000, limit=None):
    """Detokenized hypotheses for every pair of `data`, returned in the original split order."""
    model.eval()
    budget = max(max_tokens // beam, 512)
    hyps = {}
    for idx, src, _ in batches(data, max_tokens=budget, shuffle=False, limit=limit):
        for i, ids in zip(idx, translate(model, src.to(device), beam, alpha)):
            hyps[i] = decode(tokenizer, ids)
    return [hyps[i] for i in sorted(hyps)]
