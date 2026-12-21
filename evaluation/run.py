import argparse
import json
import os

import numpy as np

from evaluation.samples import answer_span, load_samples
from vtrace.model import MODEL_ID


def parse():
    ap = argparse.ArgumentParser(description="VTrace scores and RISE / MAS insertion-deletion curves for one benchmark.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--backend", choices=("hf", "vllm"), default="hf", help="model that scores the perturbed inputs")
    ap.add_argument("--scores-only", action="store_true", help="compute and cache the VTrace scores, no curves")
    ap.add_argument("--legs", default="image,joint", help="image: perturb image patches; joint: image patches and prompt tokens")
    ap.add_argument("--modes", default="deletion,insertion")
    ap.add_argument("--k", type=int, default=20, help="steps per curve")
    ap.add_argument("--gpu-mem", type=float, default=0.75, help="vLLM memory fraction")
    return ap.parse_args()


def done_qids(path, want):
    have = {}
    if os.path.exists(path):
        for r in map(json.loads, open(path)):
            have.setdefault(r["qid"], set()).add((r["leg"], r["mode"]))
    return {q for q, c in have.items() if want <= c}


def write(f, a, sample, n_input, cells):
    for (leg, mode), m in cells.items():
        f.write(json.dumps({"qid": sample.qid, "dataset": a.dataset, "leg": leg, "mode": mode,
                            "seq_len": n_input + len(sample.response_ids), "n_input": n_input, **m}) + "\n")
    f.flush()


def run_hf(a, samples, legs, modes, records):
    import torch
    from evaluation.hf_backend import curves
    from vtrace import VTrace
    vt = VTrace(a.model)
    with open(records, "a") as f:
        for n, sample in enumerate(samples, 1):
            try:
                inputs = vt.encode(sample.image, sample.prompt)
                n_input = inputs["input_ids"].shape[1]
                path = os.path.join(a.out, "scores", f"{sample.qid}.npy")
                if os.path.exists(path):
                    score = np.load(path)
                else:
                    lo, hi = answer_span(vt.tok, sample.response_ids)
                    score = vt.scores(inputs, sample.response_ids, range(n_input - 1 + lo, n_input - 1 + hi))
                    np.save(path, score)
                cells = {} if a.scores_only else curves(vt, sample, inputs, score, legs, modes, a.k)
                write(f, a, sample, n_input, cells)
                print(f"[{n}/{len(samples)}] {sample.qid} records={len(cells)}", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"[{n}/{len(samples)}] {sample.qid} out of memory, skipped", flush=True)
            torch.cuda.empty_cache()


def run_vllm(a, samples, legs, modes, records):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoProcessor
    from evaluation.vllm_backend import curves, engine
    paths = {s.qid: os.path.join(a.out, "scores", f"{s.qid}.npy") for s in samples}
    missing = [q for q, p in paths.items() if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no score under {a.out}/scores: run with --scores-only first")
    processor = AutoProcessor.from_pretrained(a.model)
    llm, sp = engine(a.model, a.gpu_mem)
    with open(records, "a") as f:
        for n, sample in enumerate(samples, 1):
            score = np.load(paths[sample.qid])
            cells = curves(llm, sp, processor, sample, score, legs, modes, a.k)
            write(f, a, sample, len(score) - len(sample.response_ids), cells)
            print(f"[{n}/{len(samples)}] {sample.qid} records={len(cells)}", flush=True)


def main():
    a = parse()
    legs, modes = a.legs.split(","), a.modes.split(",")
    os.makedirs(os.path.join(a.out, "scores"), exist_ok=True)
    records = os.path.join(a.out, "records.jsonl")
    done = done_qids(records, {(leg, mode) for leg in legs for mode in modes})
    samples = [s for s in load_samples(a.data, a.dataset) if s.qid not in done]
    (run_vllm if a.backend == "vllm" else run_hf)(a, samples, legs, modes, records)
    json.dump(vars(a), open(os.path.join(a.out, "meta.json"), "w"), indent=2)
    print(f"done: {len(samples)} questions -> {records}")


if __name__ == "__main__":
    main()
