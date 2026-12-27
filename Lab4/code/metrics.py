"""Corpus BLEU-1/2/4 (sacrebleu, 13a), mean ROUGE-L F1 and BERTScore F1 (deberta-large-mnli)."""

import os
import sys

from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU

from data import LAB_DIR

BLEU_ORDERS = (1, 2, 4)


def bleu(hyps, refs):
    """Corpus BLEU-n with uniform weights 1/n, i.e. (1), (1/2,1/2) and (1/4,...,1/4), scaled to 0-100."""
    out = {}
    for n in BLEU_ORDERS:
        result = BLEU(max_ngram_order=n, tokenize="13a").corpus_score(hyps, [refs])
        out[f"bleu{n}"] = result.score
        if n == 4:
            out["sys_len"], out["ref_len"] = result.sys_len, result.ref_len
            out["len_ratio"] = result.sys_len / result.ref_len
    return out


def sentence_bleu4(hyp, ref):
    return BLEU(tokenize="13a", effective_order=True).sentence_score(hyp, [ref]).score


def rouge_l(hyps, refs):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    per = [scorer.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)]
    return sum(per) / len(per), per


def _patch_bert_score():
    """Two bert_score 0.3.13 / transformers>=5 incompatibilities, neither of which changes any score:
    1. deberta-large-mnli ships no model_max_length, so the fast tokenizer overflows on bert_score's
       truncation call; cap it at DeBERTa's 512 positions (longest Multi30k test reference: 34 BPE tokens).
    2. an empty candidate is encoded via build_inputs_with_special_tokens([]), removed in transformers 5;
       encode "" with special tokens instead, which yields the same [CLS, SEP] sequence."""
    score_mod, utils = sys.modules["bert_score.score"], sys.modules["bert_score.utils"]
    if getattr(score_mod.get_tokenizer, "_patched", False):
        return
    original_get, original_encode = score_mod.get_tokenizer, utils.sent_encode

    def get_tokenizer(*args, **kwargs):
        tokenizer = original_get(*args, **kwargs)
        tokenizer.model_max_length = min(tokenizer.model_max_length or 512, 512)
        return tokenizer

    def sent_encode(tokenizer, sent):
        if sent.strip() == "":
            return tokenizer.encode("", add_special_tokens=True)
        return original_encode(tokenizer, sent)

    get_tokenizer._patched = True
    score_mod.get_tokenizer = get_tokenizer
    utils.sent_encode = sent_encode


def _ensure_hf_home():
    """Use <repo>/hf_home when the caller did not export HF_HOME (offline BERTScore)."""
    if os.environ.get("HF_HOME"):
        return
    bundled = LAB_DIR / "hf_home"
    if bundled.is_dir():
        os.environ["HF_HOME"] = str(bundled)


def bertscore(cands, refs):
    _ensure_hf_home()
    import bert_score  # noqa: F401  (registers bert_score.score in sys.modules)

    _patch_bert_score()
    from bert_score import score

    P, R, F1 = score(
        cands,
        refs,
        model_type="microsoft/deberta-large-mnli",
        lang="en",
        verbose=True,
    )
    avg_f1 = F1.mean().item()
    return avg_f1, F1.tolist()


def all_metrics(hyps, refs, with_bertscore=True):
    out = bleu(hyps, refs)
    out["rougeL"], rouge_per = rouge_l(hyps, refs)
    per = {"rougeL": rouge_per, "bleu4": [sentence_bleu4(h, r) for h, r in zip(hyps, refs)]}
    if with_bertscore:
        out["bertscore_f1"], per["bertscore_f1"] = bertscore(hyps, refs)
    return out, per
