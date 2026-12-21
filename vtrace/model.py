from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

from vtrace.attribution import layer_edge, multi_hop, rescale, shapley

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"


def chat_inputs(processor, image, prompt):
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")


def spans(processor, input_ids):
    """(start, end) of the image tokens and of the user's prompt text."""
    ids, tok = list(input_ids), processor.tokenizer.convert_tokens_to_ids
    s, e = ids.index(tok("<|vision_start|>")) + 1, ids.index(tok("<|vision_end|>"))
    return (s, e), (e + 1, len(ids) - 1 - ids[::-1].index(tok("<|im_end|>")))


@dataclass
class Context:
    ids: torch.Tensor
    embeds: torch.Tensor
    position_ids: torch.Tensor
    visual: torch.Tensor
    deepstack: list


def image_grid(processor, inputs):
    return tuple(int(x) // processor.image_processor.merge_size for x in inputs["image_grid_thw"][0, 1:])


class VTrace:
    def __init__(self, model_id=MODEL_ID):
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype="auto", device_map="auto", attn_implementation="eager").eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tok = self.processor.tokenizer

    @torch.no_grad()
    def __call__(self, image, prompt, response=None, target=None, max_new_tokens=1024):
        """Attribute a response of the model to the image patches and prompt tokens.

        response: text to attribute; generated greedily when None.
        target: attribute only the last occurrence of this substring of the response; the whole response when None.
        Returns {"response": str, "image": (h, w) patch scores, "text": [(token, score), ...] for the prompt}.
        """
        inputs = self.encode(image, prompt)
        n = inputs["input_ids"].shape[1]
        if response is None:
            ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)[0, n:].tolist()
        else:
            ids = self.tok(response, add_special_tokens=False)["input_ids"]
        lo, hi = self.target_span(ids, target)
        score = self.scores(inputs, ids, range(n - 1 + lo, n - 1 + hi))
        (s, e), (t0, t1) = spans(self.processor, inputs["input_ids"][0].tolist())
        prompt_ids = inputs["input_ids"][0, t0:t1].tolist()
        return {"response": self.tok.decode(ids, skip_special_tokens=True),
                "image": score[s:e].reshape(image_grid(self.processor, inputs)),
                "text": [(self.tok.decode([i]), score[p]) for p, i in zip(range(t0, t1), prompt_ids)]}

    def encode(self, image, prompt):
        return chat_inputs(self.processor, image, prompt).to(self.model.device)

    def target_span(self, ids, target):
        if target is None:
            return 0, len(ids)
        pieces = [self.tok.decode([i]) for i in ids]
        start = "".join(pieces).rfind(target)
        assert start >= 0, f"target {target!r} not found in the response"
        ends = np.cumsum([len(p) for p in pieces])
        return int(np.searchsorted(ends, start, "right")), int(np.searchsorted(ends, start + len(target), "left")) + 1

    @torch.no_grad()
    def scores(self, inputs, response_ids, targets):
        """VTrace score of every position of prompt + response, for the receivers at positions `targets`."""
        ids = torch.cat([inputs["input_ids"], torch.tensor([response_ids], device=self.model.device)], 1)
        (s, e), (t0, t1) = spans(self.processor, inputs["input_ids"][0].tolist())
        ctx = self.context(inputs, ids)
        u = multi_hop(self.edge(ctx, (s, e), (t0, t1)), list(targets))
        imgs, txts = list(range(s, e)), list(range(t0, t1))
        n = len(response_ids)
        full = self.logprob(ctx, ctx.embeds, n)
        d_img, d_txt, d_both = (full - self.logprob(ctx, self.pad(ctx.embeds, p), n) for p in (imgs, txts, imgs + txts))
        return rescale(u, imgs, txts, *shapley(d_img, d_txt, d_both))

    def context(self, inputs, ids):
        """Input embeddings with the image features scattered in, plus what the language model needs besides."""
        inner = self.model.model
        vision = inner.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
        visual = ids == self.model.config.image_token_id
        embeds = self.model.get_input_embeddings()(ids)
        embeds[visual] = torch.cat(vision.pooler_output).to(embeds.dtype)
        types = F.pad(inputs["mm_token_type_ids"], (0, ids.shape[1] - inputs["input_ids"].shape[1]))
        position_ids, _ = inner.get_rope_index(ids, types, inputs["image_grid_thw"], None, attention_mask=torch.ones_like(ids))
        return Context(ids, embeds, position_ids, visual, vision.deepstack_features)

    def forward(self, ctx, embeds, keep):
        h = self.model.model.language_model(
            inputs_embeds=embeds, position_ids=ctx.position_ids, use_cache=False,
            attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device),
            visual_pos_masks=ctx.visual, deepstack_visual_embeds=ctx.deepstack).last_hidden_state
        return self.model.lm_head(h[:, -keep:])

    def logprob(self, ctx, embeds, n):
        """Teacher-forced log-probability of the last n tokens of the sequence."""
        lp = torch.log_softmax(self.forward(ctx, embeds, keep=n + 1)[0, :-1].float(), -1)
        return lp.gather(-1, ctx.ids[0, -n:].view(-1, 1)).sum(dtype=torch.float64).item()

    def pad(self, embeds, positions):
        x = embeds.clone()
        x[0, positions] = self.model.get_input_embeddings().weight[self.tok.pad_token_id]
        return x

    def edge(self, ctx, img, txt):
        """Pairwise attribution matrix W[receiver, source] (Eq. 2-4), from one hooked forward pass."""
        cfg = self.model.config.text_config
        H, rep, d = cfg.num_attention_heads, cfg.num_attention_heads // cfg.num_key_value_heads, cfg.head_dim
        layers = self.model.model.language_model.layers
        T = ctx.ids.shape[1]
        W = torch.zeros(T, T, device=ctx.embeds.device)
        st = {}

        def accumulate(layer, x_mid):
            attn = layer.self_attn
            V = attn.v_proj(st["x_norm"]).view(T, -1, d).repeat_interleave(rep, 1).float()
            O = attn.o_proj.weight.t().reshape(H, d, -1).float()
            layer_edge(W, V, O, st["alpha"].float(), x_mid.float() - st["x"].float(), img, txt)

        hooks = []
        for layer in layers:
            hooks += [
                layer.input_layernorm.register_forward_hook(lambda m, i, o: st.update(x=i[0][0], x_norm=o[0])),
                layer.self_attn.register_forward_hook(lambda m, i, o: st.update(alpha=o[1][0])),
                layer.post_attention_layernorm.register_forward_pre_hook(
                    lambda m, i, layer=layer: accumulate(layer, i[0][0])),
            ]
        try:
            self.forward(ctx, ctx.embeds, keep=1)
        finally:
            for hook in hooks:
                hook.remove()
        return W / len(layers)
