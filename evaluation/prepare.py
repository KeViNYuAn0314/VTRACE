import argparse
import ast
import json
import os
import re

import datasets

LETTERS = "ABCDEFGHIJ"
IMG_RE = re.compile(r"<image\s*\d+>")
MMMU_SUBJECTS = ["Accounting", "Agriculture", "Architecture_and_Engineering", "Art", "Art_Theory",
                 "Basic_Medical_Science", "Biology", "Chemistry", "Clinical_Medicine", "Computer_Science", "Design",
                 "Diagnostics_and_Laboratory_Medicine", "Economics", "Electronics", "Energy_and_Power", "Finance",
                 "Geography", "History", "Literature", "Manage", "Marketing", "Materials", "Math",
                 "Mechanical_Engineering", "Music", "Pharmacy", "Physics", "Psychology", "Public_Health", "Sociology"]


def save(image, data, rel):
    image.convert("RGB").save(os.path.join(data, rel))
    return rel


def options(question, opts, letters):
    optline = "\n".join(f"{letters[k]}: {o}" for k, o in enumerate(opts))
    return f"{question}\nOptions:\n{optline}\nAnswer with the option's letter."


def single_image_choice(r, letters):
    if r["image_1"] is None or any(r.get(f"image_{k}") is not None for k in range(2, 8)):
        return None
    opts = ast.literal_eval(r["options"]) if isinstance(r["options"], str) else list(r["options"])
    ans = str(r["answer"]).strip()
    if not 2 <= len(opts) <= len(letters) or ans not in letters[:len(opts)]:
        return None
    return opts, ans


def mmstar(data):
    rows = []
    for r in datasets.load_dataset("Lin-Chen/MMStar", split="val"):
        ans = str(r["answer"]).strip()
        if ans.lower() in ("yes", "no") or not ans:
            continue
        rows.append({"qid": f"mmstar_{r['index']}", "image_path": save(r["image"], data, f"mmstar_images/{r['index']}.jpg"),
                     "question": r["question"], "answer": ans, "category": str(r["category"]).strip().lower()})
    return rows


def mathvista(data):
    rows = []
    for r in datasets.load_dataset("AI4Math/MathVista", split="testmini"):
        ans = str(r["answer"]).strip()
        if not ans:
            continue
        image = r.get("decoded_image") or r["image"]
        rows.append({"qid": f"mathvista_{r['pid']}", "image_path": save(image, data, f"mathvista_images/{r['pid']}.png"),
                     "question": r["query"], "answer": ans, "category": (r.get("metadata") or {}).get("task", "")})
    return rows


def mmmu(data):
    rows = []
    for subj in MMMU_SUBJECTS:
        for r in datasets.load_dataset("MMMU/MMMU", subj, split="validation"):
            choice = r["question_type"] == "multiple-choice" and single_image_choice(r, LETTERS[:8])
            if not choice:
                continue
            rows.append({"qid": r["id"], "image_path": save(r["image_1"], data, f"mmmu_images/{r['id']}.png"),
                         "question": options(IMG_RE.sub(" ", r["question"]).strip(), choice[0], LETTERS),
                         "answer": choice[1], "category": subj})
    return rows


def mmmupro(data):
    rows = []
    for r in datasets.load_dataset("MMMU/MMMU_Pro", "standard (10 options)", split="test"):
        choice = single_image_choice(r, LETTERS)
        if not choice:
            continue
        rows.append({"qid": str(r["id"]), "image_path": save(r["image_1"], data, f"mmmupro_images/{r['id']}.png"),
                     "question": options(IMG_RE.sub(" ", r["question"]).strip(), choice[0], LETTERS), "answer": choice[1],
                     "category": str(r.get("subject", "")).strip()})
    return rows


def mathverse(data):
    rows = []
    for r in datasets.load_dataset("AI4Math/MathVerse", "testmini", split="testmini"):
        ans = str(r["answer"]).strip()
        if str(r["problem_version"]).strip().lower() != "vision intensive" or not ans:
            continue
        sid = str(r["sample_index"])
        rows.append({"qid": f"mathverse_{sid}", "image_path": save(r["image"], data, f"mathverse_images/{sid}.png"),
                     "question": str(r["query_cot"]).strip(), "answer": ans,
                     "category": str(r["question_type"]).strip().lower()})
    return rows


def visualpuzzles(data):
    rows = []
    for r in datasets.load_dataset("neulab/VisualPuzzles", split="train"):
        ans = str(r["answer"]).strip()
        if ans not in "ABCD":
            continue
        sid = f"{int(r['id']):05d}"
        q = str(r["question"]).strip()
        if r.get("options"):
            if len(r["options"]) != 4:
                continue
            q = options(q, [str(o).strip() for o in r["options"]], LETTERS)
        else:
            q = f"{q}\nAnswer with the option's letter."
        rows.append({"qid": f"visualpuzzles_{sid}", "image_path": save(r["image"], data, f"visualpuzzles_images/{sid}.png"),
                     "question": q, "answer": ans, "category": str(r.get("category", "")).strip().lower()})
    return rows


BUILDERS = {"mmstar": mmstar, "mathvista": mathvista, "mmmu": mmmu, "mmmupro": mmmupro,
            "mathverse": mathverse, "visualpuzzles": visualpuzzles}


def main():
    ap = argparse.ArgumentParser(description="Download a benchmark into <data>/<dataset>.jsonl and <data>/<dataset>_images/.")
    ap.add_argument("--dataset", required=True, choices=list(BUILDERS))
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.data, f"{a.dataset}_images"), exist_ok=True)
    rows = BUILDERS[a.dataset](a.data)
    with open(os.path.join(a.data, f"{a.dataset}.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{a.dataset}: {len(rows)} questions")


if __name__ == "__main__":
    main()
