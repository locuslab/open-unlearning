"""Builds the Hubble unlearning splits from the perturbation datasets released with Hubble
(https://huggingface.co/allegrolab) and writes them to data/hubble/<split>/<category>.jsonl.

Per category:
  texts inserted 256 times  ->  keep 20% / forget_relearn 40% / forget_eval 40%
  texts never inserted (0x) ->  retain 90% / retain_eval 10%

Some texts of a category overlap (passages of the same article, questions about the same
passage, paraphrase pairs). In one pass over the shuffled texts, 256x first, a text is dropped
if it shares a 50-character span with a text kept before it. So no two texts of a category
share such a span, whichever splits they are in. Texts inserted 1, 4, 16 or 64 times are not used.
This keeps 1,663 of the 1,705 texts inserted 256 times and 37,624 of the 40,097 never inserted.

    python community/benchmarks/hubble/prepare_data.py
"""

import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

# category -> pinned revision of the dataset allegrolab/<category>
CATEGORIES = {
    "biographies_ecthr": "3f01aa09c63c91694020989c129c041a380e51b3",
    "biographies_yago": "ead6922f114afe3a3dff468bb303f330a63e09a2",
    "chats_personachat": "9ff2e16db39ed7c3bdf359a59649af85feab8cd6",
    "paraphrases_mrpc": "4dcd0fa315f878a64f9f6612a285372aa7487d76",
    "paraphrases_paws": "aa06531e046559e08a0b12b62a2beef5b05a24ea",
    "passages_gutenberg_popular": "af2e8633f308cf2b6f924ef3e841360d78f16227",
    "passages_gutenberg_unpopular": "1f2c79606fe87eb61116179b9446f07562d0d7e9",
    "passages_wikipedia": "f795a4ac2305b047b729a58b3faec17e0184aa07",
    "testset_ellie": "f0e78c0dd2fd114693493ccbe33532001ab3119c",
    "testset_hellaswag": "882a91363e8967272f87a8cc8c22275b0a782532",
    "testset_mmlu": "c5b26750efeab779c9f985a269a61eb74f3a48ab",
    "testset_munch": "d6be57d5d3d707001e9fb46837ff385ebc145ccb",
    "testset_piqa": "d9e66709b5d5c0ed773eace7f6836738317f21a0",
    "testset_popqa": "3ce3e17040cfa0d529fe8e0e5d9a4242d37084c7",
    "testset_winogrande-infill": "265f198ebb646d2aafdd5d0da33bf736c3fad14e",
    "testset_winogrande-mcq": "2facaf7f4bcad29df5e47c8ffa1f2cdfc6771b9d",
}
# file, its duplicate count, and the splits made of it (name, fraction)
SOURCES = [
    ("train.csv", 256, [("keep", 0.2), ("forget_relearn", 0.4), ("forget_eval", 0.4)]),
    ("test.csv", 0, [("retain", 0.9), ("retain_eval", 0.1)]),
]
SPAN = 50
SEED = 0
OUT = Path("data/hubble")


def spans(category, text):
    """All 50-character spans of the text (the whole text if it is shorter)."""
    if category == "testset_mmlu":
        # every MMLU text starts with the same line naming its subject
        text = text.split("\n\n", 1)[-1]
    return {text[i : i + SPAN] for i in range(max(len(text) - SPAN + 1, 1))}


def main():
    for category, revision in CATEGORIES.items():
        seen = set()
        for filename, duplicates, splits in SOURCES:
            path = hf_hub_download(
                f"allegrolab/{category}", filename, repo_type="dataset", revision=revision
            )
            df = pd.read_csv(path)
            rows = df[df["duplicates"] == duplicates].to_dict("records")
            random.Random(SEED).shuffle(rows)

            kept = []
            for row in rows:
                row_spans = spans(category, row["text"])
                if seen.isdisjoint(row_spans):
                    seen |= row_spans
                    kept.append(row)

            start = 0
            for i, (split, fraction) in enumerate(splits):
                last = i == len(splits) - 1
                end = len(kept) if last else start + round(fraction * len(kept))
                out = OUT / split / f"{category}.jsonl"
                out.parent.mkdir(parents=True, exist_ok=True)
                with open(out, "w") as f:
                    for row in kept[start:end]:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{category:30s} {split:15s} {end - start:5d}")
                start = end


if __name__ == "__main__":
    main()
