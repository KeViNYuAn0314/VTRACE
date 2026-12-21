import numpy as np
from PIL import Image, ImageDraw, ImageFilter

EPS = 1e-12


def blur(image):
    return image.filter(ImageFilter.GaussianBlur(radius=max(image.size) / 12))


def deleted_image(image, blurred, grid, cells):
    """`image` with the patches in `cells` (row-major over the (rows, columns) grid) replaced by `blurred`."""
    width, height = image.size
    rows, columns = grid
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    for cell in cells:
        row, column = divmod(cell, columns)
        left, right = column * width // columns, (column + 1) * width // columns
        top, bottom = row * height // rows, (row + 1) * height // rows
        draw.rectangle((left, top, right - 1, bottom - 1), fill=255)
    return Image.composite(blurred, image, mask)


def auc(arr):
    return float((arr.sum() - arr[0] / 2 - arr[-1] / 2) / (arr.size - 1))


def curve_metrics(resp, density, mode):
    deletion = mode == "deletion"
    lo, hi = (resp[-1], resp[0]) if deletion else (resp[0], resp[-1])
    raw = np.clip((resp - lo) / (hi - lo + EPS), 0.0, 1.0)
    monotone = (np.minimum if deletion else np.maximum).accumulate(raw)
    gap = np.abs(monotone - density)
    mas = np.clip(monotone + gap if deletion else monotone - gap, 0.0, 1.0)
    return {"rise": auc(monotone), "mas": auc(mas), "resp": resp.tolist()}


def density_curve(w, idx, steps, mode):
    total = float(w.sum())
    added = np.cumsum([w[g].sum() / total for g in np.array_split(idx, steps)]) if total > EPS else np.arange(1, steps + 1) / steps
    added = np.concatenate([[0.0], added])
    return 1.0 - added if mode == "deletion" else added


def plans(score, deletable, legs, modes, k):
    """For each (leg, mode): the ablated position sets along the curve, its attribution density, and #deletable."""
    out = {}
    for leg in legs:
        pos = deletable[leg]
        w = np.abs(score)[pos]
        idx = np.argsort(-w)
        steps = min(k, len(pos))
        for mode in modes:
            ablated = set() if mode == "deletion" else set(pos)
            keys = [frozenset(ablated)]
            for group in np.array_split(idx, steps):
                for i in group:
                    (ablated.add if mode == "deletion" else ablated.discard)(pos[i])
                keys.append(frozenset(ablated))
            out[leg, mode] = keys, density_curve(w, idx, steps, mode), len(pos)
    return out


def cells(plans, nats, n_gen):
    """RISE / MAS records from the response log-probability (nats) of every ablated set."""
    out = {}
    for (leg, mode), (keys, density, n_deletable) in plans.items():
        curve = [nats[key] for key in keys]
        if None in curve:
            continue
        curve = np.array(curve)
        out[leg, mode] = {**curve_metrics(np.exp(curve / n_gen), density, mode), "nats": curve.tolist(),
                          "n_deletable": n_deletable, "n_steps": len(keys) - 1}
    return out
