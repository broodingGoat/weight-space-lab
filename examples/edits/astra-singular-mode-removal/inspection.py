import math, re, statistics, torch

# Read-only: use the original final adapter, not checkpoint 21 or a scalar artifact.
print("Inspecting original-final weights; alpha/r=2; saved edits:", len(edited()))
rows = []
for name in sorted(n for n in NAMES if n.endswith(".lora_A.weight")):
    m = name[:-len(".lora_A.weight")]
    A, B = load_original(name), load_original(m + ".lora_B.weight")
    assert A.shape[0] == B.shape[1] == 16
    assert torch.isfinite(A).all() and torch.isfinite(B).all()
    ra = torch.linalg.qr(A.T, mode="r").R
    rb = torch.linalg.qr(B, mode="r").R
    # Exact nonzero singular values of 2*B@A, without constructing that matrix.
    s = 2.0 * torch.linalg.svdvals(rb @ ra.T)
    e = s.square()
    f2 = float(e.sum())
    rows.append(dict(module=m, layer=int(re.search(r"\.layers\.(\d+)\.", m).group(1)),
                     kind=m.split(".")[-1], n=A.shape[1]*B.shape[0], f2=f2,
                     s1=float(s[0]), p1=float(e[0])/max(f2, 1e-30),
                     er=f2*f2/max(float(e.square().sum()), 1e-30)))

med = {k: statistics.median(r["s1"] for r in rows if r["kind"] == k)
       for k in sorted({r["kind"] for r in rows})}
for r in rows:
    r["rel"] = r["s1"] / max(med[r["kind"]], 1e-30)
print("Modules:", len(rows), "| median update spectral norm by projection:")
print(" ".join(f"{k}={v:.4g}" for k, v in med.items()))
print("layers  update_RMS  energy-weighted_per-module_top1_share  median_participation_rank")
for start in range(0, 36, 3):
    g = [r for r in rows if start <= r["layer"] < start+3]
    en = sum(r["f2"] for r in g)
    print(f"{start:02}-{start+2:02}  {math.sqrt(en/sum(r['n'] for r in g)):.4g}  "
          f"{sum(r['f2']*r['p1'] for r in g)/max(en, 1e-30):.3f}  "
          f"{statistics.median(r['er'] for r in g):.2f}")

chosen = []
for inside in (True, False):
    g = [r for r in rows if (18 <= r["layer"] <= 23) == inside]
    chosen += sorted(g, key=lambda r: r["rel"], reverse=True)[:2]
print("Base comparisons: two largest relative s1 inside 18-23, then two outside.")
for r in chosen:
    m = r["module"]
    A, B = load_original(m + ".lora_A.weight"), load_original(m + ".lora_B.weight")
    qa, ra = torch.linalg.qr(A.T, mode="reduced")
    qb, rb = torch.linalg.qr(B, mode="reduced")
    u, s, vh = torch.linalg.svd(2.0*(rb @ ra.T), full_matrices=False)
    left, right = qb @ u[:, 0], qa @ vh[0, :]
    W = load_base(m)
    wv = W @ right  # Weight-space geometry only, not a network forward.
    gain = max(float(wv.norm()), 1e-30)
    print(f"L{r['layer']:02} {r['kind']}: s1={r['s1']:.4g} rel={r['rel']:.3f} "
          f"top1_share={r['p1']:.3f} rank={r['er']:.2f} "
          f"deltaF/baseF={math.sqrt(r['f2'])/max(float(W.norm()), 1e-30):.4g} "
          f"s1/||Wv||={float(s[0])/gain:.3f} cos(u,Wv)={float(left.dot(wv))/gain:.3f} "
          f"||(W+delta)v||/||Wv||={float((wv+s[0]*left).norm())/gain:.3f}")

# Next, if supported: selectively project/remove particular modes through A/B,
# retaining other modes; geometric prominence alone does not establish harm.
# Host causal test: original-final versus ONE candidate on the six tuning prompts,
# unchanged decoding/evaluator; compare per-task strict and functional outcomes.
