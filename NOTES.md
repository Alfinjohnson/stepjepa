# What the paper gives, and what we guessed

Paper: StepJEPA, arXiv 2611.40377 v3 (Elshabrawy, Utiyama, Aji). Target: the 19M from-scratch ProntoQA result,
**98.6% ± 2.5** test accuracy over 5 seeds, against about 50% without the JEPA loss (Table 1, Table 6).
The official code (github.com/afz225/stepjepa) was not released when we started (December 18, 2026).

## Taken from the paper

| Setting | Value | Where |
|---|---|---|
| Data | ProntoQA 5-hop, fictional, 9,000 / 200 / 800, made with the Coconut recipe | App. B; Coconut README |
| Steps | 6 per puzzle (Coconut joins each 2 sentences), s0 = "start ." | App. B |
| Backbone | SMDM-AR 19M: 8 layers, 6 heads, d=384, SwiGLU 1536, RMSNorm, RoPE, no bias | Table 15; SMDM config |
| Latents | K=2 slots, attention pooling + parameter-free LayerNorm, W_in / W_out d x d | Sec. 2.1, App. A |
| Predictor | block-causal, M=1 pass, private draft slots | Sec. 2.1, Table 16 |
| Rollouts | S_ro=2, no scheduled sampling (p_ro=0) | Table 16 |
| Positions | absolute step embeddings (J=0), compact RoPE | Table 16 |
| Losses | lam_J=1 (linear ramp), SIGReg on gold z only, w_dec=1, done BCE, answer CE, w_cot=0, alpha_g=0 | Eq. 1, App. A, Table 16 |
| SIGReg | 256 random directions, Epps-Pulley, 17 points on [-4, 4] | App. A |
| Readout | prompt-key dropout p_drop=0.5 in training only | App. A.1, Table 6 |
| Canvases | step canvas Ls=32, answer canvas La=8; loss over all canvas positions incl. pads | Table 16, App. A |
| Optimiser | AdamW, lr 5e-4, beta2 0.999, weight decay 0.05 on all params, clip 2.0, dropout 0.1 | App. E, Table 16 |
| Schedule | 60 epochs, batch 128, cosine with 0.15x floor | Table 16, App. B |
| Inference | sequential, stop when p_done > 0.5; validation-selected checkpoint | Sec. 2.3, App. B |

## Guessed (not stated, or unclear)

| What | Our choice | Why it might matter |
|---|---|---|
| Tokenizer | word-level, 123 words (paper likely LLaMA's 32k BPE) | changes sequence lengths and pad share; total params 19.3M instead of 44-52M |
| Warmup | 200 steps (~5%) | not listed for this run |
| JEPA ramp | 3,000 steps (the general rule) | ProntoQA row does not list one |
| Answer loss | only on the final rollout | text says "supervised on the predicted rollout only" |
| Losses summed | base + rollout terms for JEPA, pdec and done | App. A wording |
| SIGReg scale | mean over directions, no factor N | formula partly unreadable in our copy |
| Step embeddings | added to committed latents, drafts and readout latents | "abs. emb." only |
| Halting input | mean of the K draft slots' final hidden states (after final RMSNorm) | |
| Decoder input | K latent slots then the canvas, first word predicted from the last slot | "shifted positions" |
| Readout start | a <bos> token before the answer | Figure 3 shows <bos> |
| Safety cap | T_max = 16 thoughts | not stated |
| Attention dropout | none (residual dropout only) | |
| Init | normal(0, 0.02) everywhere | |
| AdamW beta1, eps | 0.9, 1e-8 | |

## Forced by our hardware (MacBook, Apple M4 Pro, 24 GB)

| What | Paper | Ours | Effect |
|---|---|---|---|
| Batch | 128 in one go | 128 as 4 micro-batches of 32 (gradient accumulation) | same update, but SIGReg sees 32 puzzles at a time (the paper notes this too) |
| Precision | not stated | bfloat16 autocast on the Mac GPU (MPS) | small numeric differences |
| Seeds | 5 | 1 first | |
