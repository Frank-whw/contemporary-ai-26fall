"""LSTM encoder-decoder (M1) and the same backbone with additive attention (M2)."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import PAD


class AdditiveAttention(nn.Module):
    """score(s, h) = v^T tanh(W_q s + W_k h) (Bahdanau et al., 2015)."""

    def __init__(self, query_dim, key_dim, attn_dim):
        super().__init__()
        self.w_q = nn.Linear(query_dim, attn_dim, bias=False)
        self.w_k = nn.Linear(key_dim, attn_dim, bias=True)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, query, keys, projected_keys, src_mask):
        # query (B,T,Hd), keys (B,S,2He), projected_keys (B,S,A), src_mask (B,S)
        energy = self.v(torch.tanh(self.w_q(query).unsqueeze(2) + projected_keys.unsqueeze(1)))
        energy = energy.squeeze(-1).masked_fill(~src_mask.unsqueeze(1), float("-inf"))
        weights = energy.softmax(-1)
        return weights @ keys, weights


class Seq2SeqLSTM(nn.Module):
    def __init__(self, embed, *, enc_hidden, dec_hidden, attention, attn_dim=0, layers=2, dropout=0.3):
        super().__init__()
        d = embed.embedding_dim
        self.embed = embed
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.LSTM(d, enc_hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.bridge_h = nn.Linear(2 * enc_hidden, dec_hidden)
        self.bridge_c = nn.Linear(2 * enc_hidden, dec_hidden)
        self.decoder = nn.LSTM(d, dec_hidden, layers, batch_first=True, dropout=dropout)
        self.attn = AdditiveAttention(dec_hidden, 2 * enc_hidden, attn_dim) if attention else None
        self.out = nn.Linear(dec_hidden + (2 * enc_hidden if attention else 0), d)
        self.out_bias = nn.Parameter(torch.zeros(embed.num_embeddings))
        self.layers = layers

    def encode(self, src):
        src_mask = src != PAD
        lengths = src_mask.sum(1).cpu()
        packed = pack_padded_sequence(self.drop(self.embed(src)), lengths, batch_first=True, enforce_sorted=False)
        out, (h, c) = self.encoder(packed)
        memory, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        b = src.size(0)
        h = h.view(self.layers, 2, b, -1).transpose(1, 2).reshape(self.layers, b, -1)
        c = c.view(self.layers, 2, b, -1).transpose(1, 2).reshape(self.layers, b, -1)
        state = {"h": torch.tanh(self.bridge_h(h)), "c": torch.tanh(self.bridge_c(c)), "src_mask": src_mask}
        if self.attn is not None:
            state["memory"] = memory
            state["proj"] = self.attn.w_k(memory)
        return state

    def _readout(self, dec_out, state):
        weights = None
        if self.attn is not None:
            context, weights = self.attn(dec_out, state["memory"], state["proj"], state["src_mask"])
            dec_out = torch.cat([dec_out, context], -1)
        hidden = torch.tanh(self.out(self.drop(dec_out)))
        return hidden @ self.embed.weight.t() + self.out_bias, weights

    def forward(self, src, tgt_in, tf_ratio=1.0, return_attn=False):
        state = self.encode(src)
        if tf_ratio >= 1.0:
            dec_out, _ = self.decoder(self.drop(self.embed(tgt_in)), (state["h"], state["c"]))
            logits, weights = self._readout(dec_out, state)
            return (logits, weights) if return_attn else logits
        # scheduled sampling: per-token Bernoulli choice between gold and the model's own argmax
        steps, prev = [], tgt_in[:, 0]
        for t in range(tgt_in.size(1)):
            if t > 0:
                use_gold = torch.rand(prev.shape, device=prev.device) < tf_ratio
                prev = torch.where(use_gold, tgt_in[:, t], steps[-1].argmax(-1).detach())
            logit, state = self.step(state, prev)
            steps.append(logit)
        return torch.stack(steps, 1)

    def step(self, state, prev):
        dec_out, (h, c) = self.decoder(self.drop(self.embed(prev.unsqueeze(1))), (state["h"], state["c"]))
        logits, weights = self._readout(dec_out, state)
        state = {**state, "h": h, "c": c}
        if weights is not None:
            state["last_attn"] = weights[:, 0]
        return logits[:, 0], state

    @staticmethod
    def reorder(state, idx):
        out = {}
        for key, value in state.items():
            out[key] = value.index_select(1 if key in ("h", "c") else 0, idx)
        return out
