from pathlib import Path

from PIL import Image

from vtrace import VTrace, overlay

here = Path(__file__).parent
image = Image.open(here / "images/mmstar_453.png").convert("RGB")
prompt = "How many plants are in the image?\nOptions: A: 1, B: 2, C: 3, D: 4\nAnswer with the option's letter."

vtrace = VTrace()
result = vtrace(image, prompt)

print("response:", result["response"])
print("image scores:", result["image"].shape)
for token, score in sorted(result["text"], key=lambda x: -x[1])[:5]:
    print(f"{score:8.4f}  {token!r}")
overlay(image, result["image"]).save("quickstart.png")
