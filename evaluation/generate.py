import argparse
import json
import os

from PIL import Image
from transformers import AutoProcessor

from evaluation.samples import COT_SUFFIX, GEN_BUDGET
from vtrace.model import MODEL_ID, chat_inputs

MAX_MODEL_LEN = 8192
CHUNK = 256


def requests(processor, data, rows):
    out = []
    for r in rows:
        image = Image.open(os.path.join(data, r["image_path"])).convert("RGB")
        prompt = r["question"] + COT_SUFFIX
        ids = chat_inputs(processor, image, prompt)["input_ids"][0].tolist()
        if len(ids) > MAX_MODEL_LEN - GEN_BUDGET:
            continue
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        out.append((r["qid"], ids, {"prompt": text, "multi_modal_data": {"image": image}}))
    return out


def main():
    ap = argparse.ArgumentParser(description="Greedy responses with vLLM into <data>/gen/<dataset>.jsonl.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = [json.loads(line) for line in open(os.path.join(a.data, f"{a.dataset}.jsonl"))]
    out_path = os.path.join(a.data, "gen", f"{a.dataset}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {json.loads(line)["qid"] for line in open(out_path)} if os.path.exists(out_path) else set()
    todo = [r for r in rows if r["qid"] not in done]
    llm = LLM(model=a.model, dtype="auto", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=a.gpu_mem,
              limit_mm_per_prompt={"image": 1}, enforce_eager=True, seed=0)
    processor = AutoProcessor.from_pretrained(a.model)
    sp = SamplingParams(temperature=0.0, max_tokens=GEN_BUDGET)
    n = 0
    with open(out_path, "a") as out:
        for c in range(0, len(todo), CHUNK):
            reqs = requests(processor, a.data, todo[c:c + CHUNK])
            for (qid, ids, _), o in zip(reqs, llm.generate([r[2] for r in reqs], sp)):
                if list(o.prompt_token_ids) != ids:
                    raise RuntimeError(f"{qid}: vLLM prompt ids differ from the processor's")
                out.write(json.dumps({"qid": qid, "generated_ids": list(o.outputs[0].token_ids),
                                      "generated_text": o.outputs[0].text}) + "\n")
                n += 1
            out.flush()
    print(f"{a.dataset}: {n} generated, {len(todo) - n} skipped (prompt too long) -> {out_path}")


if __name__ == "__main__":
    main()
