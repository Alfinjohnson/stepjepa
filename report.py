"""Summarise every run in runs/ into results.md (and print it).  uv run python report.py"""
import glob, json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
rows = []
for d in sorted(glob.glob(os.path.join(ROOT, "runs", "*"))):
    name = os.path.basename(d)
    f = os.path.join(d, "log.jsonl")
    if name == "smoke" or not os.path.exists(f):
        continue
    L = [json.loads(l) for l in open(f) if l.strip()]
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    a = meta.get("args") or (json.load(open(os.path.join(d, "args.json"))) if os.path.exists(os.path.join(d, "args.json")) else {})
    val = [l for l in L if l.get("split") == "valid"]
    test = [l for l in L if l.get("split") == "test"]
    train = [l for l in L if "loss" in l]
    grok = next((v["ep"] for v in val if v["acc"] >= 0.9), None)
    rows.append(dict(
        run=name, kind="w/o JEPA" if a.get("lam_j") == 0 else "StepJEPA", seed=a.get("seed"),
        epochs=f'{val[-1]["ep"] if val else 0}/{a.get("epochs", "?")}',
        best_valid=f'{max(v["acc"] for v in val):.1%}' if val else "-",
        test=f'{test[-1]["acc"]:.1%}' if test else "running" if train else "-",
        grok_epoch=grok or "-", steps=f'{val[-1]["steps"]:.1f}' if val else "-",
        hours=f'{max([l.get("sec", 0) for l in L] or [0]) / 3600:.1f}', code=meta.get("code", "pre-tracking")))
cols = ["run", "kind", "seed", "epochs", "best_valid", "test", "grok_epoch", "steps", "hours", "code"]
md = ["# Results", "", "Paper (19M from scratch, ProntoQA, 5 seeds): StepJEPA **98.6% ± 2.5**, w/o JEPA about 50%.", "",
      "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
md += ["", "grok_epoch = first epoch with validation accuracy of at least 90%. steps = average number of thoughts used."]
open(os.path.join(ROOT, "results.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
