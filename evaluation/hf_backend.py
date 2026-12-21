import torch

from evaluation.metrics import blur, cells, deleted_image, plans
from vtrace.model import image_grid, spans


@torch.no_grad()
def curves(vt, sample, inputs, score, legs, modes, k):
    """RISE / MAS with the Hugging Face model: one teacher-forced forward per distinct ablated set."""
    (s0, s1), text = spans(vt.processor, inputs["input_ids"][0].tolist())
    deletable = {"image": list(range(s0, s1)), "joint": [*range(s0, s1), *range(*text)]}
    p = plans(score, deletable, legs, modes, k)
    image, grid = sample.image, image_grid(vt.processor, inputs)
    blurred = blur(image)
    response = torch.tensor([sample.response_ids], device=vt.model.device)

    def logprob(ablated):
        cells_ = [q - s0 for q in ablated if s0 <= q < s1]
        inp = vt.encode(deleted_image(image, blurred, grid, cells_), sample.prompt) if cells_ else inputs
        assert torch.equal(inp["input_ids"], inputs["input_ids"])
        ids = torch.cat([inp["input_ids"], response], 1)
        ids[0, [q for q in ablated if not s0 <= q < s1]] = vt.tok.pad_token_id
        ctx = vt.context(inp, ids)
        return vt.logprob(ctx, ctx.embeds, response.shape[1])

    nats = {}
    for keys, _, _ in p.values():
        for key in keys:
            if key not in nats:
                nats[key] = logprob(key)
    return cells(p, nats, response.shape[1])
