"""Model registry. All four models tie source embedding, target embedding and output projection."""

from torch import nn

from data import PAD, VOCAB_SIZE

from .rnn import Seq2SeqLSTM
from .transformer import Seq2SeqTransformer

D_MODEL = 256
CONFIGS = {
    "rnn_vanilla": dict(kind="rnn", enc_hidden=288, dec_hidden=344, attention=False),
    "rnn_attn": dict(kind="rnn", enc_hidden=288, dec_hidden=320, attention=True, attn_dim=128),
    "trans_postln": dict(kind="transformer", n_head=4, d_ff=1024, layers=3, modern=False),
    "trans_modern": dict(kind="transformer", n_head=4, d_ff=684, layers=3, modern=True),
}
MODELS = tuple(CONFIGS)


def shared_embedding():
    embed = nn.Embedding(VOCAB_SIZE, D_MODEL, padding_idx=PAD)
    nn.init.normal_(embed.weight, std=D_MODEL**-0.5)
    embed.weight.data[PAD].zero_()
    return embed


def build_model(name, **overrides):
    cfg = {**CONFIGS[name], **overrides}
    kind = cfg.pop("kind")
    cls = Seq2SeqLSTM if kind == "rnn" else Seq2SeqTransformer
    return cls(shared_embedding(), **cfg)


def count_params(model):
    """(total, backbone): backbone excludes the single tied 8000x256 embedding matrix."""
    total = sum(p.numel() for p in model.parameters())
    return total, total - model.embed.weight.numel()
