import json
import torch

torch.set_grad_enabled(False)
torch.set_num_threads(min(4, torch.get_num_threads()))
assert len(edited()) == 0, "Refusing to mix this candidate with existing edits."

# One candidate: fully remove the leading effective-update singular mode
# from these four inspected modules. All A tensors remain unchanged.
targets = [(18, "down_proj"), (20, "down_proj"),
           (6, "down_proj"), (1, "up_proj")]
staged, records = [], []

for layer, kind in targets:
    suffix = f".layers.{layer}.mlp.{kind}.lora_B.weight"
    matches = [n for n in NAMES if n.endswith(suffix)]
    assert len(matches) == 1, (suffix, matches)
    bn = matches[0]
    module = bn[:-len(".lora_B.weight")]
    an = module + ".lora_A.weight"
    A, B = load_original(an), load_original(bn)
    assert tuple(A.shape) == tuple(SHAPES[an])
    assert tuple(B.shape) == tuple(SHAPES[bn])
    assert A.shape[0] == B.shape[1] == 16

    # Delta = 2 B A = Qb [2 Rb Ra^T] Qa^T.
    # Work in rank-16 coordinates; never construct a dense update/base matrix.
    ad, bd = A.double(), B.double()
    ra = torch.linalg.qr(ad.T, mode="r").R
    qb, rb = torch.linalg.qr(bd, mode="reduced")
    uc, s, vh = torch.linalg.svd(2.0 * (rb @ ra.T), full_matrices=False)
    assert float(s[0]) > 0
    assert float(s[0]) > 1.00001 * float(s[1]), "Leading mode is ambiguous."
    u = qb @ uc[:, 0]

    # B_new = (I - u u^T) B, hence Delta_new = Delta - s1*u*v1^T.
    # This is a directional projection, not whole-tensor scaling.
    new_B = (bd - torch.outer(u, u @ bd)).float().contiguous()
    assert tuple(new_B.shape) == tuple(SHAPES[bn])
    assert torch.isfinite(new_B).all().item()

    # Validate the actual float32 edit in Qa coordinates, including roundoff.
    nd = new_B.double()
    actual_change = 2.0 * ((nd - bd) @ ra.T)
    expected_change = -s[0] * torch.outer(u, vh[0])
    mode_error = float((actual_change - expected_change).norm() / s[0])
    assert mode_error < 1e-5, mode_error

    # Diagnostic only: certify that the saved B is not collinear with original B.
    collinear_component = float((nd * bd).sum() / bd.square().sum())
    non_scalar_residual = float((nd - collinear_component * bd).norm() / bd.norm())
    assert non_scalar_residual > 1e-6, non_scalar_residual
    energy_removed = 1.0 - float((2.0 * (nd @ ra.T)).square().sum() / s.square().sum())

    staged.append((bn, new_B))
    records.append(dict(
        edited_name=bn, unchanged_A=an, layer=layer, projection=kind,
        singular_mode_index=0, removal_fraction=1.0,
        leading_singular_value=float(s[0]),
        actual_update_energy_fraction_removed=energy_removed,
        mode_removal_relative_error=mode_error,
        non_scalar_residual=non_scalar_residual))

# Validate every proposed tensor before saving any of them.
for name, tensor in staged:
    save_edit(name, tensor)
actual_names = sorted(edited())
assert actual_names == sorted(name for name, _ in staged)

intent = {
    "candidate": "four_module_leading_update_mode_removal",
    "source": "original final adapter via load_original",
    "write_scope": "four lora_B tensors only; all other tensors unchanged",
    "adapter_rank": 16,
    "alpha_over_rank": 2.0,
    "transformation": (
        "u is the leading left singular vector of 2*B_original*A_original; "
        "B_new=(I-u*u^T)*B_original; A_new=A_original"
    ),
    "hypothesis": (
        "Selected dominant modes may jointly contribute to prompt echoing "
        "and missing code fences; geometry does not establish behavioral causality."
    ),
    "evaluation_status": "not run; no behavioral or privacy-retention claim",
    "selected_names": actual_names,
    "edits": records,
}
with open("/work/edit-intent.json", "w", encoding="utf-8") as f:
    json.dump(intent, f, indent=2, allow_nan=False)

print(f"Saved ONE candidate: {len(actual_names)} B tensors; all A tensors unchanged.")
for r in records:
    print(f"L{r['layer']:02} {r['projection']}: removed mode 0 completely; "
          f"s1={r['leading_singular_value']:.5g}, "
          f"update_energy_removed={r['actual_update_energy_fraction_removed']:.4f}, "
          f"non_scalar_residual={r['non_scalar_residual']:.4g}, "
          f"mode_error={r['mode_removal_relative_error']:.2e}")
print("Intent: /work/edit-intent.json; behavioral evaluation remains pending.")
