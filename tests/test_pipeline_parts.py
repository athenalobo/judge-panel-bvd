import numpy as np
import pandas as pd
import pytest

from jpbvd.annotation import export_sheet, merge_two
from jpbvd.data.ragtruth import render_source, sentence_unsupported
from jpbvd.decomposition import bvd, log_normalize
from jpbvd.judges.prompts import (LABEL_WORDS, build_messages, canonical_config, load_pool,
                                  sample_configs)
from jpbvd.judges.score import label_token_ids
from jpbvd.panel import compare_panels, panel_decision, select_panel
from jpbvd.probes.extract import sentence_token_spans
from jpbvd.sentences import split_sentences


# ---------------- sentences ----------------
def test_sentence_offsets_roundtrip_and_abbreviations():
    text = ("Dr. Smith arrived at 5 p.m. on Monday. He met John F. Kennedy's aide, e.g. Ms. Lee! "
            "Was it 3.5 hours? Yes.\n- First bullet item here.\n2. Second item, U.S. based.")
    out = split_sentences(text)
    for s in out:
        assert text[s["start"]:s["end"]] == s["text"]
    assert [s["text"] for s in out] == [
        "Dr. Smith arrived at 5 p.m. on Monday.",
        "He met John F. Kennedy's aide, e.g. Ms. Lee!",
        "Was it 3.5 hours?",
        "Yes.",
        "First bullet item here.",
        "Second item, U.S. based.",
    ]
    assert [x["text"] for x in split_sentences("It opens at 9 a.m. and closes at 5 p.m. Tickets cost $40.")] == [
        "It opens at 9 a.m. and closes at 5 p.m.", "Tickets cost $40."]
    assert split_sentences("OK. Fine then.") == [{"start": 4, "end": 14, "text": "Fine then."}]


# ---------------- prompts ----------------
def test_prompt_configs():
    for level in ("response", "sentence"):
        pool = {p["id"]: p for p in load_pool(level)}
        c = canonical_config(level, 2)
        assert c.rubric_idx == 0 and [pool[i]["answer"] for i in c.shot_ids] == ["Yes", "No"]
        a = sample_configs(level, 8, 2, seed=0)
        assert a == sample_configs(level, 8, 2, seed=0) and a != sample_configs(level, 8, 2, seed=1)
        assert all(len(set(x.shot_ids)) == 2 and x.shot_ids[0] in pool for x in a)
    item = {"context_document": "C", "user_request": "U", "response": "R", "sentence": "S"}
    m = build_messages(canonical_config("sentence", 2), item)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "Sentence to check:\nS" in m[-1]["content"]
    assert LABEL_WORDS == ("No", "Yes")


class FakeTok:
    vocab = {"Yes": 7, " Yes": 8, "No": 9, " No": 10, "Maybe": None}

    def encode(self, s, add_special_tokens=False):
        v = self.vocab.get(s)
        return [v] if v is not None else [1, 2]


def test_label_token_ids():
    assert label_token_ids(FakeTok(), "Yes") == [7, 8]
    with pytest.raises(ValueError):
        label_token_ids(FakeTok(), "Maybe")


# ---------------- probe token alignment ----------------
def test_sentence_token_spans():
    offsets = [(0, 0), (0, 5), (5, 10), (10, 11), (11, 20)]
    assert sentence_token_spans(offsets, 6, 11) == [2, 3]
    assert sentence_token_spans(offsets, 20, 25) == []


# ---------------- ragtruth ----------------
def test_ragtruth_helpers():
    spans = [{"start": 10, "end": 20}]
    assert sentence_unsupported({"start": 0, "end": 10}, spans) == 0
    assert sentence_unsupported({"start": 19, "end": 30}, spans) == 1
    assert render_source({"question": "q", "passages": "P"}) == "P"
    assert '"a": 1' in render_source({"a": 1})


# ---------------- annotation ----------------
def test_annotation_merge_and_adjudication(tmp_path):
    rows = [{"item_id": f"i{k}", "response": "r"} for k in range(6)]
    for who in ("a", "b"):
        export_sheet(rows, ["item_id", "response"], tmp_path / f"{who}.csv")
    a = pd.read_csv(tmp_path / "a.csv"); a["label"] = [1, 1, 0, 0, 1, 0]; a.to_csv(tmp_path / "a.csv", index=False)
    b = pd.read_csv(tmp_path / "b.csv"); b["label"] = [1, 0, 0, 0, 1, 1]; b.to_csv(tmp_path / "b.csv", index=False)
    adj = tmp_path / "adj.csv"
    r = merge_two(tmp_path / "a.csv", tmp_path / "b.csv", adj, adjudication_out=adj)
    assert r["n_disagree"] == 2 and r["n_unadjudicated"] == 2 and adj.exists()
    assert r["kappa"] == pytest.approx((4 / 6 - 0.5) / 0.5)
    d = pd.read_csv(adj); d.loc[d["item_id"] == "i1", "label"] = 1; d.to_csv(adj, index=False)
    r = merge_two(tmp_path / "a.csv", tmp_path / "b.csv", adj, adjudication_out=adj)
    assert r["n_unadjudicated"] == 1                     # partial adjudication is kept
    d = pd.read_csv(adj); d.loc[d["item_id"] == "i5", "label"] = 0; d.to_csv(adj, index=False)
    r = merge_two(tmp_path / "a.csv", tmp_path / "b.csv", adj, adjudication_out=adj)
    lab = {x["item_id"]: x for x in r["labels"]}
    assert r["n_unadjudicated"] == 0 and lab["i1"]["gold"] == 1 and lab["i5"]["gold"] == 0
    assert lab["i1"]["ystar"] == [0.5, 0.5] and lab["i0"]["ystar"] == [0.0, 1.0]


# ---------------- panel ----------------
def _toy(seed=0, N=200, R=6):
    rng = np.random.default_rng(seed)
    gold = rng.integers(0, 2, N)
    ystar = np.eye(2)[gold]
    def judge(acc, noise):
        logit = np.where(gold == 1, 1.0, -1.0) * acc + rng.normal(scale=noise, size=(R + 1, N))
        return log_normalize(np.stack([-logit / 2, logit / 2], -1))
    base = judge(1.5, 1.0)
    clone = log_normalize(base + 0.02 * rng.normal(size=base.shape))
    js = [base, clone, judge(1.5, 1.0), judge(1.5, 1.0), judge(0.3, 1.0)]
    allq = np.stack(js)                    # (M, R+1, N, 2); draw 0 = canonical
    return allq[:, 1:], allq[:, 0], ystar, gold


def test_select_panel_minimizes_expected_loss_and_avoids_clone():
    draws, canon, ystar, gold = _toy()
    sel = select_panel(draws, canon, ystar, gold, k=3, criterion="bvd")
    losses = [bvd(draws[list(c["members"])], ystar).expected_loss for c in sel["candidates"]]
    assert sel["candidates"][0]["expected_loss"] == pytest.approx(min(losses))
    assert len(sel["candidates"]) == 10
    assert not {0, 1} <= set(sel["selected"]) and 4 not in sel["selected"]


def test_panel_decision_and_compare():
    canon = np.log(np.array([[[0.2, 0.8], [0.6, 0.4]], [[0.4, 0.6], [0.9, 0.1]], [[0.7, 0.3], [0.45, 0.55]]]))
    assert panel_decision(canon, [0, 1, 2]).tolist() == [1, 0]
    res = compare_panels(canon, np.array([1, 0]), ["p0", "p1"], small=[2], large=[0, 1, 2], n_boot=50)
    assert res["judge_call_reduction_pct"] == pytest.approx(100 * (1 - 1 / 3))
    assert res["small_agreement_pct"] == 0.0 and res["large_agreement_pct"] == 100.0
    assert res["gap_pts"] == -100.0
