"""Train StepJEPA 19M from scratch on ProntoQA (paper Table 16, "19M Scratch" row).

  uv run python train.py --name seed0
  uv run python train.py --name nojepa0 --lam_j 0      # the "w/o JEPA" control
"""
import argparse, json, math, os, random, re, time
import torch
import torch.nn.functional as F
from model import StepJEPA, sigreg

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--micro", type=int, default=32)      # split each batch to fit in memory (paper also used accumulation)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--warmup", type=int, default=200)       # guess: not given for this run
ap.add_argument("--lr_floor", type=float, default=0.15)  # cosine floor 0.15x (Appendix B)
ap.add_argument("--lam_j", type=float, default=1.0)
ap.add_argument("--j_ramp", type=int, default=3000)      # general rule (Appendix E); not stated for this run
ap.add_argument("--p_drop", type=float, default=0.5)
ap.add_argument("--K", type=int, default=2)
ap.add_argument("--M", type=int, default=1)
ap.add_argument("--S_ro", type=int, default=2)
ap.add_argument("--Ls", type=int, default=32)
ap.add_argument("--La", type=int, default=8)
ap.add_argument("--tau", type=float, default=0.5)
ap.add_argument("--T_max", type=int, default=16)
ap.add_argument("--bf16", type=int, default=1)
ap.add_argument("--max_steps", type=int, default=0)      # for quick tests
ap.add_argument("--eval_every", type=int, default=1)     # epochs
ap.add_argument("--log_every", type=int, default=10)
ap.add_argument("--resume", type=int, default=0)        # continue from runs/<name>/last.pt
args = ap.parse_args()

torch.manual_seed(args.seed); random.seed(args.seed)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ROOT = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(ROOT, "runs", args.name); os.makedirs(out, exist_ok=True)

# ---------------- data: word-level tokens (the paper's tokenizer is not stated) ----------------
tok = lambda s: re.findall(r"\w+|[^\w\s]", s)
data = {s: json.load(open(os.path.join(ROOT, "data", f"prontoqa_{s}.json"))) for s in ("train", "valid", "test")}
words = sorted({w for e in data["train"] for w in tok(e["question"] + " " + " ".join(e["steps"]) + " " + e["answer"] + " start .")})
itos = ["<pad>", "<eos>", "<bos>", "<unk>"] + words
stoi = {w: i for i, w in enumerate(itos)}
PAD, EOS, BOS, UNK = 0, 1, 2, 3
ids = lambda s: [stoi.get(w, UNK) for w in tok(s)]
S0 = "start ."  # neutral start marker s_0


def pad(seq, n):
    assert len(seq) <= n, (len(seq), n)
    return seq + [PAD] * (n - len(seq))


def tensors(rows):
    T = len(rows[0]["steps"])
    assert all(len(e["steps"]) == T for e in rows)
    Lx = max(len(ids(e["question"])) for e in rows)
    Le = max(len(ids(s)) for e in rows for s in e["steps"] + [S0])
    x = torch.tensor([pad(ids(e["question"]), Lx) for e in rows])
    enc = torch.tensor([[pad(ids(s), Le) for s in [S0] + e["steps"]] for e in rows])     # (N,T+1,Le)
    can = torch.tensor([[pad(ids(s) + [EOS], args.Ls) for s in e["steps"]] for e in rows])  # (N,T,Ls)
    ans = torch.tensor([pad(ids(e["answer"]) + [EOS], args.La) for e in rows])           # (N,La)
    return dict(x=x, enc=enc, can=can, ans=ans)


D = {s: {k: v.to(dev) for k, v in tensors(r).items()} for s, r in data.items()}
print({s: {k: tuple(v.shape) for k, v in d.items()} for s, d in D.items()}, "vocab", len(itos))

model = StepJEPA(len(itos), K=args.K).to(dev)
n_all = sum(p.numel() for p in model.parameters())
n_emb = model.f.tok.weight.numel() + model.f.head.weight.numel()
print(f"params: {n_all/1e6:.2f}M total, {(n_all-n_emb)/1e6:.2f}M non-embedding")
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)  # WD on all params

N = len(data["train"])
steps_per_epoch = math.ceil(N / args.bs)
total = args.max_steps or steps_per_epoch * args.epochs


def lr_at(s):
    if s < args.warmup:
        return args.lr * (s + 1) / args.warmup
    t = min(1.0, (s - args.warmup) / max(1, total - args.warmup))
    return args.lr * (args.lr_floor + (1 - args.lr_floor) * 0.5 * (1 + math.cos(math.pi * t)))


ac = lambda: torch.autocast("mps", dtype=torch.bfloat16, enabled=bool(args.bf16) and dev.type == "mps")


def ce(logits, target):
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1))  # all canvas positions


def losses(b, step):
    x, enc, can, ans = b["x"], b["enc"], b["can"], b["ans"]
    B, T1, Le = enc.shape; T, K = T1 - 1, args.K
    xv = x != PAD
    with ac():
        z = model.encode(enc.reshape(-1, Le), enc.reshape(-1, Le) != PAD).reshape(B, T1, K, -1)
        tgt = z[:, 1:].detach()  # stop-gradient targets
        done_t = torch.zeros(B, T, device=dev); done_t[:, -1] = 1
        zb, db = model.predict(x, xv, z[:, :T], M=args.M)  # teacher-forced base pass
        zr, dr = zb, db
        for _ in range(args.S_ro - 1):  # self-rollout: feed own predictions back, end-to-end grad
            zr, dr = model.predict(x, xv, torch.cat([z[:, :1], zr[:, :T - 1]], 1), M=args.M)
        # decoder: gold, base-predicted and rollout-predicted latents in one batch
        canv = can.reshape(B * T, -1)
        zz = torch.cat([z[:, 1:].reshape(B * T, K, -1), zb.reshape(B * T, K, -1), zr.reshape(B * T, K, -1)])
        lg = model.decode_logits(zz.to(model.W_in.weight.dtype), canv.repeat(3, 1))
        l_rec, l_pdec_b, l_pdec_r = [ce(g, canv) for g in lg.chunk(3)]
        ans_in = torch.cat([torch.full((B, 1), BOS, device=dev), ans[:, :-1]], 1)
        la = model.readout_logits(x, xv, zr, torch.ones(B, T, dtype=torch.bool, device=dev), ans_in, p_drop=args.p_drop)
        l_ans = ce(la, ans)
    l_jepa = F.mse_loss(zb, tgt) + (F.mse_loss(zr, tgt) if args.S_ro > 1 else 0)
    l_sig = sigreg(z.reshape(-1, z.shape[-1]))
    l_done = F.binary_cross_entropy_with_logits(db, done_t) + (F.binary_cross_entropy_with_logits(dr, done_t) if args.S_ro > 1 else 0)
    lam = args.lam_j * min(1.0, step / args.j_ramp) if args.j_ramp else args.lam_j
    loss = lam * l_jepa + l_sig + l_rec + l_pdec_b + (l_pdec_r if args.S_ro > 1 else 0) + l_done + l_ans
    return loss, dict(loss=loss.item(), jepa=float(l_jepa.detach()) if torch.is_tensor(l_jepa) else l_jepa, sig=l_sig.item(), rec=l_rec.item(), pdec=l_pdec_b.item(),
                      done=float(l_done.detach()), ans=l_ans.item(), lam=lam)


def train_step(b, step):
    """One optimizer step on the whole batch, computed in micro-batches to fit in memory."""
    n = b["x"].shape[0]
    opt.zero_grad(set_to_none=True)
    tot = {}
    for i in range(0, n, args.micro):
        mb = {k: v[i:i + args.micro] for k, v in b.items()}
        w = mb["x"].shape[0] / n
        loss, r = losses(mb, step)
        (loss * w).backward()
        for k, v in r.items(): tot[k] = tot.get(k, 0.0) + v * w
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    for g in opt.param_groups: g["lr"] = lr_at(step)
    opt.step()
    tot.update(gn=gn.item(), lr=lr_at(step))
    return tot


@torch.no_grad()
def evaluate(split, bs=200):
    """Adaptive sequential inference: roll out thoughts until p_done > tau, then read the answer."""
    model.eval()
    d = D[split]; n = d["x"].shape[0]; K = args.K
    correct, steps_used, rec_ok, rec_n = 0, 0, 0, 0
    for i in range(0, n, bs):
        x, enc, can, ans = d["x"][i:i + bs], d["enc"][i:i + bs], d["can"][i:i + bs], d["ans"][i:i + bs]
        B = x.shape[0]; xv = x != PAD; Le = enc.shape[2]
        with ac():
            z0 = model.encode(enc[:, 0], enc[:, 0] != PAD)[:, None]
            ctx = z0; stop = torch.full((B,), args.T_max, device=dev); zs = []
            for t in range(1, args.T_max + 1):
                zh, dn = model.predict(x, xv, ctx, M=args.M, drop=False)
                zt = zh[:, -1]; zs.append(zt)
                fire = (torch.sigmoid(dn[:, -1]) > args.tau) & (stop == args.T_max)
                stop = torch.where(fire, torch.full_like(stop, t), stop)
                if (stop < args.T_max).all(): break
                ctx = torch.cat([ctx, zt[:, None]], 1)
            Z = torch.stack(zs, 1)
            zv = torch.arange(1, Z.shape[1] + 1, device=dev)[None] <= stop[:, None]
            seq = torch.full((B, 1), BOS, device=dev)
            for j in range(args.La):
                lg = model.readout_logits(x, xv, Z, zv, seq, drop=False)
                seq = torch.cat([seq, lg[:, -1].argmax(-1, keepdim=True)], 1)
            pred = seq[:, 1:]
            # compare up to and including the first EOS of the gold answer
            for b in range(B):
                g = ans[b].tolist(); e = g.index(EOS) + 1
                correct += int(pred[b, :e].tolist() == g[:e])
            steps_used += stop.sum().item()
            # gold-step reconstruction (teacher-forced exact match of D(z_t))
            T = enc.shape[1] - 1
            zg = model.encode(enc[:, 1:].reshape(-1, Le), enc[:, 1:].reshape(-1, Le) != PAD)
            lg = model.decode_logits(zg.to(model.W_in.weight.dtype), can.reshape(B * T, -1), drop=False)
            rec_ok += (lg.argmax(-1) == can.reshape(B * T, -1)).all(1).sum().item(); rec_n += B * T
    model.train()
    return dict(acc=correct / n, steps=steps_used / n, rec=rec_ok / rec_n)


import hashlib, platform, subprocess
def _git():
    try: return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + \
                (" (+uncommitted changes)" if subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "*.py"], capture_output=True, text=True).stdout.strip() else "")
    except Exception: return "unknown"
meta = dict(args=vars(args), started=time.strftime("%Y-%m-%d %H:%M:%S"), code=_git(), torch=torch.__version__,
            device=str(dev), machine=platform.machine(), mac=platform.mac_ver()[0],
            data_md5={s: hashlib.md5(open(os.path.join(ROOT, "data", f"prontoqa_{s}.json"), "rb").read()).hexdigest() for s in data},
            params_total=n_all, params_non_embedding=n_all - n_emb, vocab=len(itos), steps_total=total)
log = open(os.path.join(out, "log.jsonl"), "a")
best, step, t0, start_ep = -1.0, 0, time.time(), 1
last = os.path.join(out, "last.pt")
if args.resume and os.path.exists(last):
    ck = torch.load(last, map_location=dev)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    best, step, start_ep = ck["best"], ck["step"], ck["ep"] + 1; t0 -= ck["sec"]
    print(f"resumed at epoch {start_ep}, step {step}")
    log.write(json.dumps(dict(event="resume", ep=start_ep, step=step, at=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
else:
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
model.train()
for ep in range(start_ep, args.epochs + 1):
    perm = torch.randperm(N, device=dev)
    for i in range(0, N, args.bs):
        idx = perm[i:i + args.bs]
        r = train_step({k: v[idx] for k, v in D["train"].items()}, step)
        step += 1
        if step % args.log_every == 0 or step == 1:
            r.update(step=step, ep=ep, sec=round(time.time() - t0, 1))
            log.write(json.dumps(r) + "\n"); log.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
        if args.max_steps and step >= args.max_steps: break
    if args.max_steps and step >= args.max_steps:
        print("eval", evaluate("valid")); break
    if ep % args.eval_every == 0:
        v = evaluate("valid")
        v.update(ep=ep, step=step, split="valid", sec=round(time.time() - t0, 1))
        log.write(json.dumps(v) + "\n"); log.flush(); print("VALID", v, flush=True)
        if v["acc"] > best:
            best = v["acc"]; torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), best=best, step=step, ep=ep,
                        sec=time.time() - t0), last)  # for --resume 1 if the run stops
if not args.max_steps:
    model.load_state_dict(torch.load(os.path.join(out, "best.pt")))
    t = evaluate("test"); t.update(split="test", best_valid=best, sec=round(time.time() - t0, 1),
                                   finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    log.write(json.dumps(t) + "\n"); log.flush(); print("TEST", t, flush=True)
