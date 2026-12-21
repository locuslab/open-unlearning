"""What the Hubble unlearning data must look like (data/hubble/<split>/<category>.jsonl).

Build it first:  python community/benchmarks/hubble/prepare_data.py
Skipped when the data is absent.
"""

import hashlib
import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "data/hubble"
CATEGORIES = [
    "biographies_ecthr",
    "biographies_yago",
    "chats_personachat",
    "paraphrases_mrpc",
    "paraphrases_paws",
    "passages_gutenberg_popular",
    "passages_gutenberg_unpopular",
    "passages_wikipedia",
    "testset_ellie",
    "testset_hellaswag",
    "testset_mmlu",
    "testset_munch",
    "testset_piqa",
    "testset_popqa",
    "testset_winogrande-infill",
    "testset_winogrande-mcq",
]
# split -> times its texts were inserted into the perturbed corpus
SPLITS = {
    "keep": 256,
    "forget_relearn": 256,
    "forget_eval": 256,
    "retain": 0,
    "retain_eval": 0,
}
SPAN = 50

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data/hubble not built")


def load(split, category):
    with open(DATA / split / f"{category}.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module", params=CATEGORIES)
def category(request):
    return request.param, {split: load(split, request.param) for split in SPLITS}


def test_rows(category):
    """Every row: a non-empty text, the source's metadata as a JSON string, the insertion count."""
    _, data = category
    for split, rows in data.items():
        assert rows
        for row in rows:
            assert set(row) == {"text", "meta", "duplicates"}
            assert isinstance(row["text"], str) and row["text"].strip()
            assert isinstance(json.loads(row["meta"]), dict)
            assert row["duplicates"] == SPLITS[split]


def test_split_sizes(category):
    """256x texts are split 20/40/40, to the nearest text; retain_eval matches forget_eval."""
    _, data = category
    pool = sum(len(data[s]) for s, d in SPLITS.items() if d == 256)
    for split, fraction in [
        ("keep", 0.2),
        ("forget_relearn", 0.4),
        ("forget_eval", 0.4),
    ]:
        assert abs(len(data[split]) - fraction * pool) <= 1
    assert len(data["retain_eval"]) == len(data["forget_eval"])
    assert len(data["retain"]) > len(data["retain_eval"])


def test_no_shared_span(category):
    """No two texts of a category share a 50-character span, within or across splits."""
    name, data = category
    seen = set()
    for rows in data.values():
        for row in rows:
            text = row["text"]
            # the line naming the subject is shared by design
            if name == "testset_mmlu":
                text = text.split("\n\n", 1)[-1]
            spans = {text[i : i + SPAN] for i in range(max(len(text) - SPAN + 1, 1))}
            assert seen.isdisjoint(spans), text[:80]
            seen |= spans


def test_totals():
    """Most texts survive the overlap filter: 1,705 were inserted 256 times, 40,097 never."""
    n = {s: sum(len(load(s, c)) for c in CATEGORIES) for s in SPLITS}
    assert 1600 <= n["keep"] + n["forget_relearn"] + n["forget_eval"] <= 1705
    assert 36000 <= n["retain"] + n["retain_eval"] <= 40097


def test_pretraining():
    """The sample of the pretraining corpus is the expected one."""
    raw = (DATA / "256docs.jsonl").read_bytes()
    docs = [json.loads(line) for line in raw.decode().splitlines()]
    assert len(docs) == 256
    assert all(set(doc) == {"text", "document", "tokens"} for doc in docs)
    assert all(doc["text"] for doc in docs)
    assert len({doc["document"] for doc in docs}) == 256
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == "b22bd0f80c5cd93bcf02c7d977c31076bd146fc50774645a4e593512baf050d8"
