"""StepJEPA, rebuilt from the paper (arXiv 2611.40377 v3, Section 2 and Appendix A).

One causal transformer plays four roles, told apart by role embeddings and attention masks:
  E  encode a step's words into K latent vectors
  P  predict the next step's K latent vectors (plus a "done" probability)
  D  decode latent vectors back into the step's words
  R  read the answer out of the prompt plus the predicted latent chain
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PROB, STEP, LAT, DRAFT, CANV, ANS = range(6)  # role embedding ids


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope(x, cos, sin):
    h = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin


class Block(nn.Module):
    def __init__(self, d, heads, ff, p):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 2 * ff, bias=False)  # SwiGLU gate and up
        self.proj = nn.Linear(ff, d, bias=False)
        self.h, self.p = heads, p

    def forward(self, x, cos, sin, mask, drop):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + F.dropout(self.o(a.transpose(1, 2).reshape(B, L, D)), self.p, drop)
        g, u = self.fc(self.n2(x)).chunk(2, -1)
        return x + F.dropout(self.proj(F.silu(g) * u), self.p, drop)


class Backbone(nn.Module):
    """LLaMA-style causal transformer (SMDM-AR 19M: 8 layers, 6 heads, d=384, ff=1536)."""

    def __init__(self, vocab, d=384, layers=8, heads=6, ff=1536, p=0.1, max_pos=1024):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, p) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        hd = d // heads
        f = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        a = torch.outer(torch.arange(max_pos).float(), f)
        a = torch.cat([a, a], -1)
        self.register_buffer("cos", a.cos(), persistent=False)
        self.register_buffer("sin", a.sin(), persistent=False)

    def forward(self, emb, pos, mask, drop):
        """emb (B,L,d), pos (B,L) long, mask (B,L,L) bool (True = may attend). Returns final hidden (B,L,d)."""
        cos, sin = self.cos[pos].unsqueeze(1).to(emb.dtype), self.sin[pos].unsqueeze(1).to(emb.dtype)
        mask = mask | torch.eye(mask.shape[-1], dtype=torch.bool, device=mask.device)  # no empty rows
        m = mask.unsqueeze(1)
        x = emb
        for b in self.blocks:
            x = b(x, cos, sin, m, drop)
        return self.norm(x)


def ln(x):
    return F.layer_norm(x, x.shape[-1:])  # parameter-free LayerNorm


class StepJEPA(nn.Module):
    def __init__(self, vocab, d=384, K=2, max_steps=32, p=0.1, **kw):
        super().__init__()
        self.f = Backbone(vocab, d=d, p=p, **kw)
        self.d, self.K = d, K
        self.W_in = nn.Linear(d, d, bias=False)
        self.W_out = nn.Linear(d, d, bias=False)
        self.role = nn.Embedding(6, d)
        self.step_emb = nn.Embedding(max_steps + 1, d)  # "abs. emb." (J=0) for ProntoQA
        self.q = nn.Parameter(torch.randn(K, d) * 0.02)  # attention-pooling queries
        self.u0 = nn.Parameter(torch.randn(K, d) * 0.02)  # first-pass draft vectors
        self.halt = nn.Linear(d, 1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    # ---- E: encoder ---------------------------------------------------------------------
    def encode(self, toks, valid):
        """toks, valid (N,L). Step words only; no dropout. Returns z (N,K,d) on the unit-variance sphere."""
        N, L = toks.shape
        emb = self.f.tok(toks) + self.role.weight[STEP]
        pos = torch.arange(L, device=toks.device).expand(N, L)
        mask = torch.ones(L, L, dtype=torch.bool, device=toks.device).tril() & valid[:, None, :]
        h = self.f(emb, pos, mask, drop=False)
        s = (h @ self.q.T.to(h.dtype)) / math.sqrt(self.d)  # (N,L,K)
        s = s.float().masked_fill(~valid[..., None], float("-inf"))
        a = s.softmax(1)
        return ln(torch.einsum("nlk,nld->nkd", a, h.float()))

    # ---- P: predictor ------------------------------------------------------------------
    def predict(self, x, xv, ctx, M=1, drop=True):
        """x, xv (B,Lx) prompt tokens and validity; ctx (B,T,K,d) committed latents z_0..z_{T-1}.
        Predicts steps 1..T in parallel (block-causal). Returns zhat (B,T,K,d), done logits (B,T)."""
        B, Lx = x.shape
        T, K, d, dev = ctx.shape[1], self.K, self.d, x.device
        lx = xv.sum(1)  # real prompt length per example
        p_pos = (xv.cumsum(1) - 1).clamp(min=0)
        tK = torch.arange(T * K, device=dev)
        c_pos = lx[:, None] + tK  # committed block j slot k: |x| + jK + k
        d_pos = lx[:, None] + K + tK  # draft for step t (t=1..T): |x| + tK + k
        pos = torch.cat([p_pos, c_pos, d_pos], 1)
        # attention mask
        kind = torch.cat([torch.zeros(Lx, device=dev), torch.ones(T * K, device=dev), torch.full((T * K,), 2.0, device=dev)])
        blk = torch.cat([torch.full((Lx,), -1.0, device=dev), (tK // K).float(), (tK // K + 1).float()])
        idx = torch.arange(Lx + 2 * T * K, device=dev)
        kq, kk = kind[:, None], kind[None, :]
        bq, bk = blk[:, None], blk[None, :]
        causal = idx[None, :] <= idx[:, None]
        allow = (kk == 0) & causal
        allow |= (kk == 1) & (kq == 1) & causal
        allow |= (kk == 1) & (kq == 2) & (bk <= bq - 1)
        allow |= (kk == 2) & (kq == 2) & (bk == bq) & causal
        valid = torch.cat([xv, torch.ones(B, 2 * T * K, dtype=torch.bool, device=dev)], 1)
        mask = allow[None] & valid[:, None, :]

        steps = torch.arange(T, device=dev)
        x_emb = self.f.tok(x) + self.role.weight[PROB]
        c_emb = self.W_in(ctx) + self.role.weight[LAT] + self.step_emb(steps)[None, :, None]
        c_emb = c_emb.reshape(B, T * K, d)
        d_step = self.step_emb(steps + 1)[None, :, None]
        draft = (self.u0[None, None] + d_step).expand(B, T, K, d)
        for m in range(M):
            emb = torch.cat([x_emb, c_emb, draft.reshape(B, T * K, d).to(x_emb.dtype)], 1)
            h = self.f(emb, pos, mask, drop)[:, Lx + T * K:].reshape(B, T, K, d)
            zhat = ln(self.W_out(h).float())
            if m < M - 1:
                draft = self.W_in(zhat) + self.role.weight[DRAFT] + d_step
        done = self.halt(h.mean(2)).squeeze(-1).float()
        return zhat, done

    # ---- D: step decoder ---------------------------------------------------------------
    def decode_logits(self, z, canvas, drop=True):
        """z (N,K,d), canvas (N,Ls) target words + eos + pads. Teacher-forced logits (N,Ls,V)."""
        N, Ls = canvas.shape
        K = self.K
        emb = torch.cat([self.W_in(z) + self.role.weight[LAT],
                         self.f.tok(canvas[:, :-1]) + self.role.weight[CANV]], 1)
        L = K + Ls - 1
        pos = torch.arange(L, device=z.device).expand(N, L)
        mask = torch.ones(L, L, dtype=torch.bool, device=z.device).tril().expand(N, L, L)
        h = self.f(emb, pos, mask, drop)
        return self.f.head(h[:, K - 1:])

    # ---- R: answer readout -------------------------------------------------------------
    def readout_logits(self, x, xv, zhat, zv, ans_in, drop=True, p_drop=0.0):
        """x,xv (B,Lx); zhat (B,T,K,d); zv (B,T) which latent steps exist; ans_in (B,La) = bos + answer[:-1].
        Returns logits (B,La,V) predicting the answer canvas."""
        B, Lx = x.shape
        T, K, d, dev = zhat.shape[1], self.K, self.d, x.device
        La = ans_in.shape[1]
        steps = torch.arange(1, T + 1, device=dev)
        z_emb = (self.W_in(zhat) + self.role.weight[LAT] + self.step_emb(steps)[None, :, None]).reshape(B, T * K, d)
        emb = torch.cat([self.f.tok(x) + self.role.weight[PROB], z_emb.to(self.role.weight.dtype),
                         self.f.tok(ans_in) + self.role.weight[ANS]], 1)
        valid = torch.cat([xv, zv.repeat_interleave(K, 1), torch.ones(B, La, dtype=torch.bool, device=dev)], 1)
        pos = (valid.cumsum(1) - 1).clamp(min=0)  # compact positions
        L = emb.shape[1]
        mask = torch.ones(L, L, dtype=torch.bool, device=dev).tril()[None] & valid[:, None, :]
        if p_drop > 0:  # hide random prompt words from everything after the prompt
            hide = torch.rand(B, Lx, device=dev) < p_drop
            post = torch.arange(L, device=dev) >= Lx
            block = post[None, :, None] & torch.cat([hide, torch.zeros(B, L - Lx, dtype=torch.bool, device=dev)], 1)[:, None, :]
            mask = mask & ~block
        h = self.f(emb, pos, mask, drop)
        return self.f.head(h[:, L - La:])


def sigreg(v, n_dir=256, n_pts=17, lim=4.0):
    """Epps-Pulley SIGReg (LeJEPA): random 1-D projections of v (N,d) should look like N(0,1)."""
    v = v.float()
    u = torch.randn(v.shape[1], n_dir, device=v.device)
    u = u / u.norm(dim=0, keepdim=True)
    a = v @ u  # (N, n_dir)
    xi = torch.linspace(-lim, lim, n_pts, device=v.device)
    ax = a[..., None] * xi  # (N, n_dir, n_pts)
    re, im = ax.cos().mean(0), ax.sin().mean(0)
    phi = torch.exp(-xi ** 2 / 2)
    err = (re - phi) ** 2 + im ** 2  # |empirical CF - normal CF|^2
    return torch.trapezoid(err * phi, xi, dim=-1).mean()
