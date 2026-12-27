"""Unit checks that need no dataset download. Run: python tests/test_all.py"""

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import BOS, EOS, PAD, UNK, VOCAB_SIZE, build_tokenizer, decode  # noqa: E402
from decode import beam_search, greedy, max_steps  # noqa: E402
from metrics import bleu, rouge_l  # noqa: E402
from models import MODELS, build_model, count_params  # noqa: E402


def random_batch(b=3, s=9, t=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(4, VOCAB_SIZE, (b, s), generator=g)
    tgt = torch.randint(4, VOCAB_SIZE, (b, t), generator=g)
    src[:, -1], tgt[:, 0] = EOS, BOS
    src[1, -3:] = torch.tensor([EOS, PAD, PAD])
    return src, tgt


def test_param_alignment():
    rows = {name: count_params(build_model(name)) for name in MODELS}
    for name, (total, backbone) in rows.items():
        print(f"  {name:13s} total={total:>9,d} backbone={backbone:>9,d}")
    for col, label in ((0, "total"), (1, "backbone")):
        values = [r[col] for r in rows.values()]
        spread = (max(values) - min(values)) / min(values)
        print(f"  {label} spread = {spread:.4%}")
        assert spread <= 0.03, f"{label} spread {spread:.2%} > 3%"


def test_weight_tying():
    for name in MODELS:
        model = build_model(name)
        matrices = [p for p in model.parameters() if p.shape == (VOCAB_SIZE, 256)]
        assert len(matrices) == 1, f"{name} has {len(matrices)} vocab x d matrices"


def test_causal_mask():
    """Changing target tokens after position t must leave logits at positions <= t untouched."""
    src, tgt = random_batch()
    for name in MODELS:
        torch.manual_seed(0)
        model = build_model(name).eval()
        with torch.no_grad():
            base = model(src, tgt)
            for t in range(tgt.size(1) - 1):
                changed = tgt.clone()
                changed[:, t + 1 :] = torch.randint(4, VOCAB_SIZE, changed[:, t + 1 :].shape)
                out = model(src, changed)
                assert torch.allclose(base[:, : t + 1], out[:, : t + 1], atol=1e-5), f"{name} leaks at t={t}"
                assert not torch.allclose(base[:, t + 1 :], out[:, t + 1 :]), f"{name} ignores future input"


def test_causal_gradient():
    """d logits[t] / d embedding(input[t']) must be exactly zero for every t' > t."""
    src, tgt = random_batch()
    for name in MODELS:
        model = build_model(name).eval()
        emb = model.embed
        captured = {}

        def hook(module, inputs, output):
            if inputs[0] is tgt_ref[0]:
                output.retain_grad()
                captured["emb"] = output

        tgt_ref = [tgt]
        handle = emb.register_forward_hook(hook)
        logits = model(src, tgt)
        handle.remove()
        for t in range(tgt.size(1)):
            model.zero_grad()
            captured["emb"].grad = None
            logits[:, t].sum().backward(retain_graph=True)
            grad = captured["emb"].grad.abs().sum(-1)
            assert grad[:, t + 1 :].sum().item() == 0.0, f"{name}: future gradient at t={t}"
            assert grad[:, : t + 1].min().item() > 0.0, f"{name}: missing past gradient at t={t}"


def test_step_matches_forward():
    """Incremental decoding used by greedy/beam search reproduces the teacher-forced logits."""
    src, tgt = random_batch()
    for name in MODELS:
        model = build_model(name).eval()
        with torch.no_grad():
            full = model(src, tgt)
            state = model.encode(src)
            for t in range(tgt.size(1)):
                logit, state = model.step(state, tgt[:, t])
                assert torch.allclose(logit, full[:, t], atol=1e-4), f"{name} step mismatch at t={t}"


def test_beam1_equals_greedy():
    src, _ = random_batch(b=6, s=12)
    for name in MODELS:
        torch.manual_seed(1)
        model = build_model(name).eval()
        with torch.no_grad():
            model.out_bias[EOS] = 3.0
        ref = greedy(model, src)
        assert any(len(r) < max_steps(src) - 1 for r in ref), f"{name}: no hypothesis hit EOS"
        for alpha in (0.0, 0.6):
            assert beam_search(model, src, beam=1, alpha=alpha) == ref, f"{name}: beam=1 alpha={alpha} != greedy"
        assert len(beam_search(model, src, beam=4, alpha=0.6)) == src.size(0)


def test_bpe_fits_train_only():
    train = {"de": ["ein hund läuft im park", "zwei hunde spielen"] * 50, "en": ["a dog runs in the park", "two dogs play"] * 50}
    with tempfile.TemporaryDirectory() as tmp:
        tok = build_tokenizer(train, path=Path(tmp) / "bpe.json")
    vocab = tok.get_vocab()
    assert [vocab[s] for s in ("<pad>", "<bos>", "<eos>", "<unk>")] == [PAD, BOS, EOS, UNK]
    assert "▁hund" in vocab and "▁dogs" in vocab
    # a word and characters that only exist outside the train split are never merged into the vocab
    assert "▁quokka" not in vocab
    assert UNK in tok.encode("quokka").ids
    assert decode(tok, tok.encode("zwei hunde spielen im park").ids) == "zwei hunde spielen im park"
    assert UNK in tok.encode("spielen.").ids, "'.' never occurs in this train split"


def test_metric_sanity():
    refs = ["A man in an orange hat starring at something.", "Two dogs play in the park."]
    m = bleu(refs, refs)
    assert abs(m["bleu1"] - 100) < 1e-6 and abs(m["bleu4"] - 100) < 1e-6 and m["len_ratio"] == 1.0
    assert abs(rouge_l(refs, refs)[0] - 1.0) < 1e-9
    hyp = ["A man in an orange hat stares at something.", "Two dogs are playing in a park."]
    m = bleu(hyp, refs)
    assert 0 < m["bleu4"] < m["bleu2"] < m["bleu1"] < 100


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(fn.__name__)
        fn()
        print("  ok")
    print(f"{len(tests)} tests passed")
