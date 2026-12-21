import bisect
import itertools
import json
import os
from dataclasses import dataclass

from PIL import Image

COT_SUFFIX = "\n\nLook at the image carefully and reason step by step, then end with a line 'Final answer: <answer>'."
GEN_BUDGET = 2048


@dataclass
class Sample:
    qid: str
    image_path: str
    prompt: str
    response_ids: list

    @property
    def image(self):
        return Image.open(self.image_path).convert("RGB")


def load_samples(data, dataset):
    """Questions with a finished generated response (shorter than the generation budget)."""
    gen = {g["qid"]: g["generated_ids"] for g in map(json.loads, open(os.path.join(data, "gen", f"{dataset}.jsonl")))}
    return [Sample(r["qid"], os.path.join(data, r["image_path"]), r["question"] + COT_SUFFIX, gen[r["qid"]])
            for r in map(json.loads, open(os.path.join(data, f"{dataset}.jsonl")))
            if r["qid"] in gen and len(gen[r["qid"]]) < GEN_BUDGET]


def answer_span(tok, ids):
    """Response tokens of the final answer: after the last 'Final answer:', trailing end-of-turn tokens dropped."""
    texts = [tok.decode([i]) for i in ids]
    idx = "".join(texts).lower().rfind("final answer:")
    starts = list(itertools.accumulate([0] + [len(t) for t in texts[:-1]]))
    lo, hi = bisect.bisect_right(starts, idx) + 2, len(ids)
    while hi > lo and ids[hi - 1] in (tok.eos_token_id, tok.pad_token_id):
        hi -= 1
    return (lo, hi) if idx >= 0 and hi > lo else (len(ids) - 1, len(ids))
