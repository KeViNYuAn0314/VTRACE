import json
from pathlib import Path

from PIL import Image

from vtrace import VTrace, overlay

here = Path(__file__).parent
out = here / "outputs"
out.mkdir(exist_ok=True)
vtrace = VTrace()

for ex in json.load(open(here / "examples.json")):
    image = Image.open(here / ex["image"]).convert("RGB")
    response = vtrace(image, ex["prompt"])["response"]
    answer = response.rsplit("Final answer:", 1)[-1].strip() if "Final answer:" in response else None
    result = vtrace(image, ex["prompt"], response=response, target=answer)
    name = Path(ex["image"]).stem
    overlay(image, result["image"]).save(out / f"{name}.png")
    top = sorted(result["text"], key=lambda x: -x[1])[:5]
    print(f"{name}: answer {answer!r}, top prompt tokens {[t for t, _ in top]}")
