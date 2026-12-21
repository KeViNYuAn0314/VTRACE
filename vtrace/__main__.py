import argparse

from PIL import Image

from vtrace import MODEL_ID, VTrace, overlay

ap = argparse.ArgumentParser(prog="python -m vtrace", description="Attribute a Qwen3-VL response to image patches and prompt tokens.")
ap.add_argument("image")
ap.add_argument("prompt")
ap.add_argument("--response", help="response to attribute (default: generate one)")
ap.add_argument("--target", help="attribute only this part of the response (default: all of it)")
ap.add_argument("--out", default="vtrace.png", help="where to save the image heatmap")
ap.add_argument("--top", type=int, default=10, help="number of prompt tokens to print")
ap.add_argument("--model", default=MODEL_ID)
a = ap.parse_args()

image = Image.open(a.image).convert("RGB")
result = VTrace(a.model)(image, a.prompt, a.response, a.target)
print(result["response"], "\n")
for token, score in sorted(result["text"], key=lambda x: -x[1])[:a.top]:
    print(f"{score:10.4f}  {token!r}")
overlay(image, result["image"]).save(a.out)
print(f"\nheatmap -> {a.out}")
