"""CPU testleri. İlk çalıştırmada GPT-2 sözlüğü indirilir."""

import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from dataloader import ShardLoader
from hellaswag import choice_losses, encode_choice
from model import GPT, GPTConfig
from prepare_data import tokenize, write_shards
from train import generate
from turkish_eval import bits_per_byte, build_choice_set
from utils import EOT, enc

TINY = dict(block_size=64, vocab_size=50257, n_layer=2, n_head=2, n_embd=32)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(**TINY)).eval()


def test_124m_parameter_count():
    with torch.device("meta"):
        assert GPT(GPTConfig()).num_params() == 124_439_808


def test_hf_weights_give_identical_logits():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    hf = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        n_positions=64, vocab_size=50257, n_layer=2, n_head=2, n_embd=32)).eval()
    ours = GPT.from_hf(hf, GPTConfig(**TINY)).eval()
    x = torch.randint(0, 50257, (2, 20))
    with torch.no_grad():
        assert torch.allclose(ours(x)[0], hf(x).logits, atol=1e-5)


def test_shards_keep_every_token_and_do_not_leak(tmp_path):
    docs = [np.array([EOT] + [i] * 7, dtype=np.uint16) for i in range(20)]  # 8'er token
    sizes = write_shards(iter(docs), tmp_path, shard_size=20, max_tokens=110)
    files = sorted(tmp_path.glob("*.npy"), key=lambda f: f.name.split("_")[1])
    assert sum(sizes) == 110 and [f.name[:5] for f in files] == ["val_0"] + ["train"] * 5
    val, train = np.load(files[0]), np.concatenate([np.load(f) for f in files[1:]])
    assert np.array_equal(val, np.concatenate(docs)[:20])
    assert np.array_equal(train, np.concatenate(docs[3:])[:90])  # 3. belgenin kalanı atıldı


def test_tokenize_round_trip():
    (ids,) = tokenize(["  Şu köşe yaz köşesi.  ", "   "])
    assert ids[0] == EOT and ids.dtype == np.uint16
    assert enc.decode(ids[1:].tolist()) == "Şu köşe yaz köşesi."


def test_loader_order_epoch_and_resume(tmp_path):
    np.save(tmp_path / "train_00001.npy", np.arange(0, 25, dtype=np.uint16))
    np.save(tmp_path / "train_00002.npy", np.arange(100, 117, dtype=np.uint16))
    np.save(tmp_path / "train_00003.npy", np.arange(5, dtype=np.uint16))  # çok kısa: atlanmalı
    loader = ShardLoader(tmp_path, "train", B=2, T=4)
    firsts, states = [], []
    for _ in range(7):
        states.append(loader.state_dict())
        x, y = loader.next_batch()
        assert torch.equal(x.flatten()[1:], y.flatten()[:-1])
        firsts.append(x[0, 0].item())
    assert firsts == [0, 8, 16, 100, 108, 0, 8]
    assert loader.epoch == 1
    loader.load_state_dict(states[3])
    assert loader.next_batch()[0][0, 0].item() == firsts[3]


def test_choice_scores_only_the_ending():
    x, y = encode_choice("A man is sitting on a roof. he", "starts pulling up roofing.", 64)
    end = enc.encode_ordinary(" starts pulling up roofing.")
    assert [t for t in y if t != -100] == end
    first = y.index(end[0])
    assert enc.decode([x[first]]) == " he"  # ilk devam token'ı bağlamın son token'ından tahmin edilir


def test_batched_choice_losses_match_one_by_one(model):
    examples = [{"ctx": "The cat", "endings": ["sat.", "ran away quickly from it.", "is", "a b c d"], "label": 0},
                {"ctx": "A much longer context sentence here", "endings": ["x", "y z", "w", "ok then"], "label": 1}]
    total, count = choice_losses(model, examples, "cpu", torch.float32)
    for i, e in enumerate(examples):
        for j, ending in enumerate(e["endings"]):
            ctx, end = enc.encode_ordinary(e["ctx"]), enc.encode_ordinary(" " + ending)
            ids = torch.tensor([ctx + end])
            with torch.no_grad():
                logp = F.log_softmax(model(ids)[0][0], dim=-1)
            expected = -sum(logp[len(ctx) - 1 + k, t].item() for k, t in enumerate(end))
            assert count[i, j] == len(end) and total[i, j].item() == pytest.approx(expected, rel=1e-4)


def test_generate_never_emits_padding_vocab():
    big = GPT(GPTConfig(**{**TINY, "vocab_size": 50304})).eval()
    with torch.no_grad():
        big.lm_head.weight[50257:] = 100 * big.lm_head.weight[:47]  # dolgu token'larını çekici yap
    texts = generate(big, "Hello", "cpu", torch.float32, n=2, new_tokens=5)
    assert len(texts) == 2 and all(t.startswith("Hello") for t in texts)


def test_bits_per_byte_of_uniform_model(model):
    with torch.no_grad():
        model.lm_head.weight.zero_()  # bütün token'lar eşit olasılıklı
    ids = [EOT] + enc.encode_ordinary("Bugün hava çok güzel. " * 30)
    tokens = np.array(ids[:129], dtype=np.uint16)
    expected = 128 * np.log2(50257) / len(enc.decode_bytes(ids[1:129]))
    assert bits_per_byte(model, tokens, "cpu", torch.float32) == pytest.approx(expected, rel=1e-4)


def test_turkish_choices_are_valid():
    doc = " ".join(f"Bu cümle belgenin {i} numaralı ve yeterince uzun olan cümlesidir." for i in range(12))
    ids = [EOT] + enc.encode_ordinary(doc)
    examples = build_choice_set(np.array(ids * 5 + [EOT], dtype=np.uint16), limit=3)
    assert len(examples) == 3
    for e in examples:
        assert len(set(e["endings"])) == 4
        number = lambda s: int(s.split()[3])
        assert number(e["endings"][e["label"]]) == number(e["ctx"].split(". ")[-1]) + 1


def test_padded_model_ignores_extra_logits(model):
    expanded = GPT(GPTConfig(**{**TINY, "vocab_size": 50304})).eval()
    with torch.no_grad():
        for name, dst in expanded.named_parameters():
            src = dict(model.named_parameters())[name]
            dst[:len(src)].copy_(src)
        expanded.lm_head.weight[50257:].mul_(500)
    q = [{"ctx": "It was", "endings": ["raining", "snowing here", "dark", "late"], "label": 1}]
    a, _ = choice_losses(model, q, "cpu", torch.float32)
    b, _ = choice_losses(expanded, q, "cpu", torch.float32)
    assert torch.allclose(a, b, atol=1e-5)


def test_empty_and_invalid_questions(model):
    from hellaswag import evaluate
    with pytest.raises(ValueError):
        evaluate(model, [], "cpu", torch.float32)
    with pytest.raises(ValueError):
        evaluate(model, [{"ctx": "x", "endings": ["a", "b"], "label": 0}], "cpu", torch.float32)
    with pytest.raises(ValueError):
        encode_choice("a", "", 20)


def test_choice_order_and_correct_count(model):
    from hellaswag import evaluate
    examples = [{"ctx": "Hello" * i, "endings": ["world", "did it", "there", "one two three"], "label": i % 4}
                for i in [5, 1, 3, 9, 2]]
    r = evaluate(model, examples, "cpu", torch.float32, 2)
    total, count = choice_losses(model, examples, "cpu", torch.float32)
    assert r["predictions"] == (total / count).argmin(1).tolist()
    assert r["correct"] == sum(a == b for a, b in zip(r["predictions"], r["labels"]))


def test_report_requires_same_questions():
    from hellaswag import question_hash
    from report import compatible
    examples = [{"ctx": "A", "label": 1}, {"ctx": "B", "label": 1}]
    base = dict(scoring="test", examples=2, labels=[1, 1], question_sha256=question_hash(examples))
    assert compatible(base, base, False)
    assert not compatible(base, dict(base, question_sha256=question_hash(examples[::-1])), False)
    tr = dict(base, bpb_targets=5, bpb_sha256="prefix", bpb_block=64)
    assert compatible(tr, tr, True)
    assert not compatible(tr, dict(tr, bpb_sha256="different"), True)


def test_bpb_counts_the_short_last_block(model):
    with torch.no_grad():
        model.lm_head.weight.zero_()
    tokens = np.array([EOT] + [1] * 64 + [EOT, 2, 3], dtype=np.uint16)
    for n in (1, 3):
        assert bits_per_byte(model, tokens, "cpu", torch.float32, n) == pytest.approx(np.log2(50257), rel=1e-4)


def test_training_resume_and_report(tmp_path, monkeypatch):
    import sys
    import train
    import report
    for split in ("train", "val"):
        np.save(tmp_path / f"{split}_00000.npy", np.arange(65, dtype=np.uint16))
    monkeypatch.setitem(train.MODEL_PRESETS, "tiny", TINY)
    run = tmp_path / "run"
    args = ["train.py", "--data", str(tmp_path), "--out", str(run), "--model", "tiny",
            "--batch-size", "2", "--seq-len", "8", "--grad-accum", "1", "--eval-every", "2",
            "--val-batches", "1", "--device", "cpu", "--max-steps"]
    monkeypatch.setattr(sys, "argv", args + ["2"])
    train.main()
    monkeypatch.setattr(sys, "argv", args + ["3", "--resume"])
    train.main()
    s = report.read_json(run / "summary.json")
    rows = [json.loads(l) for l in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    t = [r for r in rows if r["type"] == "train"]
    assert [r["step"] for r in t] == [0, 1, 2]
    assert [r["step"] for r in rows if r["type"] == "val"] == [0, 2, 3]
    assert s["tokens_seen"] == 48 and s["last_train_loss"] == t[-1]["loss"]
    assert s["avg_tok_per_sec"] == pytest.approx(48 / sum(r["seconds"] for r in t))
    monkeypatch.setattr(sys, "argv", ["report.py", str(run)])
    report.main()
    assert (run / "loss.png").stat().st_size > 1000
    assert "Eğitimde görülen token | 48" in (run / "RESULTS.md").read_text(encoding="utf-8")
