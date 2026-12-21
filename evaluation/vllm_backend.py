from evaluation.metrics import blur, cells, deleted_image, plans
from vtrace.model import chat_inputs, image_grid, spans

CHUNK = 64


def engine(model, gpu_mem):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, seed=0, gpu_memory_utilization=gpu_mem, max_model_len=8192, max_logprobs=20,
              limit_mm_per_prompt={"image": 1}, max_num_batched_tokens=4096, async_scheduling=False,
              enable_prefix_caching=False, max_num_seqs=1)
    return llm, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1, detokenize=False)


def generate(llm, sp, prompts):
    try:
        return llm.generate(prompts, sp, use_tqdm=False)
    except Exception:
        return [generate_one(llm, sp, p) for p in prompts]


def generate_one(llm, sp, prompt):
    try:
        return llm.generate([prompt], sp, use_tqdm=False)[0]
    except Exception:
        return None


def response_logprob(out, expect_ids, n_gen):
    got = list(out.prompt_token_ids)
    if got != expect_ids:
        return None
    return sum(out.prompt_logprobs[i][got[i]].logprob for i in range(len(got) - n_gen, len(got)))


def curves(llm, sp, processor, sample, score, legs, modes, k):
    """RISE / MAS on a vLLM engine: prompt log-probabilities of every distinct ablated set, batched."""
    inputs = chat_inputs(processor, sample.image, sample.prompt)
    ids = inputs["input_ids"][0].tolist()
    (s0, s1), text = spans(processor, ids)
    full_ids, n_gen = ids + sample.response_ids, len(sample.response_ids)
    deletable = {"image": list(range(s0, s1)), "joint": [*range(s0, s1), *range(*text)]}
    p = plans(score, deletable, legs, modes, k)
    image, grid = sample.image, image_grid(processor, inputs)
    blurred = blur(image)
    pad_id = processor.tokenizer.pad_token_id
    image_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def request(ablated):
        patches = [q - s0 for q in ablated if s0 <= q < s1]
        expect = list(full_ids)
        for q in ablated:
            if not s0 <= q < s1:
                expect[q] = pad_id
        prompt = {"prompt_token_ids": expect[:s0] + [image_pad] + expect[s1:],
                  "multi_modal_data": {"image": deleted_image(image, blurred, grid, patches) if patches else image}}
        return prompt, expect

    order = list(dict.fromkeys(key for keys, _, _ in p.values() for key in keys))
    reqs = {key: request(key) for key in order}
    nats = {}
    for c in range(0, len(order), CHUNK):
        chunk = order[c:c + CHUNK]
        for key, out in zip(chunk, generate(llm, sp, [reqs[key][0] for key in chunk])):
            nats[key] = None if out is None else response_logprob(out, reqs[key][1], n_gen)
    return cells(p, nats, n_gen)
