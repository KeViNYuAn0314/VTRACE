import argparse
import json
import os
from statistics import fmean


def cells(run):
    per = {}
    for line in open(os.path.join(run, "records.jsonl")):
        r = json.loads(line)
        per.setdefault((r["leg"], r["mode"]), {})[r["qid"]] = r
    return per


def main():
    ap = argparse.ArgumentParser(description="Mean RISE / MAS per run, leg and mode.")
    ap.add_argument("runs", nargs="+")
    runs = ap.parse_args().runs
    rows = []
    for run in runs:
        for (leg, mode), recs in sorted(cells(run).items()):
            rows.append((os.path.basename(os.path.normpath(run)), leg, mode, len(recs),
                         fmean(r["rise"] for r in recs.values()), fmean(r["mas"] for r in recs.values())))
    if len(runs) > 1:
        for leg, mode in sorted({(r[1], r[2]) for r in rows}):
            sub = [r for r in rows if r[1:3] == (leg, mode)]
            rows.append(("mean", leg, mode, len(sub), fmean(r[4] for r in sub), fmean(r[5] for r in sub)))
    width = max(len(r[0]) for r in rows)
    print(f"{'run':{width}}  {'leg':5}  {'mode':9}  {'n':>5}  {'rise':>6}  {'mas':>6}")
    for run, leg, mode, n, rise, mas in rows:
        print(f"{run:{width}}  {leg:5}  {mode:9}  {n:5d}  {rise:.4f}  {mas:.4f}")


if __name__ == "__main__":
    main()
