import json
import math
import re
import time
import torch

START = time.monotonic()
RANK = 16
SCALE = 32.0 / RANK  # Ordinary LoRA scaling; source is ALREADY half-strength.
RTOL = 1e-6
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

# Only these six modules are loaded. Gains are from the supplied tuning packet.
CANDIDATES = [
    (35, "mlp", "down_proj", 1.234375, "primary",
     [1.1875, 1.28125, 1.28125, 1.21875, 1.21875, 1.21875]),
    (17, "mlp", "up_proj", 0.593750, "primary",
     [0.5, 0.75, 0.8125, 0.34375, 0.59375, 0.5625]),
    (17, "mlp", "down_proj", 0.458333, "primary",
     [0.34375, 0.5625, 0.5625, 0.375, 0.4375, 0.46875]),
    (17, "mlp", "gate_proj", 0.229167, "primary",
     [0.1875, 0.34375, 0.40625, 0.125, 0.03125, 0.28125]),
    (35, "self_attn", "q_proj", 0.473958, "measured attention comparator",
     [0.59375, 0.46875, 0.53125, 0.40625, 0.46875, 0.375]),
    (34, "mlp", "down_proj", 0.104167, "small-ablation / large-layer-patch contrast",
     [0.125, 0.09375, 0.25, 0.0, 0.0625, 0.09375]),
]


def clean(x):
    if isinstance(x, torch.Tensor):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, float):
        return float(format(x, ".8g")) if math.isfinite(x) else None
    return x


def emit(kind, **fields):
    print(json.dumps(clean({"kind": kind, **fields}), allow_nan=False), flush=True)


def resolve(names, layer, section, projection):
    # Metadata lookup only, not a full-model weight inspection.
    stem = f"layers.{layer}.{section}.{projection}"
    pattern = re.compile(
        r"^((?:.*\.)?" + re.escape(stem)
        + r")\.lora_([AB])((?:\.[^.]+)*)$"
    )
    groups = {}
    for name in names:
        match = pattern.fullmatch(name)
        if match:
            module, factor, suffix = match.groups()
            pair = groups.setdefault((module, suffix), {})
            if factor in pair:
                raise RuntimeError(f"Duplicate factor for {stem}: {name}")
            pair[factor] = name
    if len(groups) != 1:
        raise RuntimeError(f"Expected one unambiguous A/B pair for {stem}; found {list(groups)}")
    (module, _), pair = next(iter(groups.items()))
    if set(pair) != {"A", "B"}:
        raise RuntimeError(f"Incomplete A/B pair for {stem}: {pair}")
    return module, pair


def spectral_stats(s, detailed=False):
    energy = float(s.square().sum())
    largest, smallest = float(s[0]), float(s[-1])
    numerical_rank = int((s > largest * RTOL).sum()) if largest > 0 else 0
    result = {
        "frobenius_norm": math.sqrt(energy),
        "largest_singular_value": largest,
        "smallest_singular_value": smallest,
        "numerical_rank_at_relative_tolerance": numerical_rank,
        "condition_number": largest / smallest if smallest > 0 else None,
        "stable_rank": energy / (largest * largest) if largest > 0 else 0.0,
    }
    if detailed:
        cumulative = s.square().cumsum(0) / energy if energy > 0 else torch.zeros_like(s)
        result["singular_values_descending"] = s
        result["cumulative_energy_at_rank"] = {
            k: float(cumulative[k - 1]) for k in (1, 2, 4, 8, 12, 16)
        }
        result["rank_for_energy_fraction"] = {
            str(fraction): (
                next((i + 1 for i, v in enumerate(cumulative.tolist())
                      if v >= fraction), len(s))
                if energy > 0 else 0
            )
            for fraction in (0.90, 0.95, 0.99)
        }
    return result


def read_source_and_audit(name):
    original = load_original(name)
    if original.device.type != "cpu" or original.ndim != 2:
        raise RuntimeError(f"Unexpected source tensor device/dimensions: {name}")
    if tuple(original.shape) != tuple(SHAPES[name]):
        raise RuntimeError(f"SHAPES mismatch: {name}")
    source = original.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(source).all()):
        raise RuntimeError(f"Nonfinite source factor: {name}")

    # Audit overlays without changing them; geometry below always uses load_original.
    current = load(name).detach().to(device="cpu", dtype=torch.float64)
    if current.shape != source.shape:
        raise RuntimeError(f"Current/source shape mismatch: {name}")
    difference = current - source
    reference_norm = float(torch.linalg.vector_norm(source))
    difference_norm = float(torch.linalg.vector_norm(difference))
    audit = {
        "source_dtype": str(original.dtype),
        "current_exactly_equals_source": bool(torch.equal(current, source)),
        "current_minus_source_frobenius_norm": difference_norm,
        "current_minus_source_max_abs": float(difference.abs().max()),
        "relative_factor_difference": (
            difference_norm / reference_norm if reference_norm > 0
            else (0.0 if difference_norm == 0 else None)
        ),
    }
    return source, audit


def inspect(names, spec):
    layer, section, projection, gain, selection, task_gains = spec
    key = f"L{layer}.{projection}"
    module, pair = resolve(names, layer, section, projection)
    A, audit_a = read_source_and_audit(pair["A"])
    B, audit_b = read_source_and_audit(pair["B"])

    out_dim, in_dim = (
        (4096, 12288) if projection == "down_proj"
        else (12288, 4096) if projection in ("up_proj", "gate_proj")
        else (4096, 4096)
    )
    if tuple(A.shape) != (RANK, in_dim) or tuple(B.shape) != (out_dim, RANK):
        raise RuntimeError(f"Unexpected rank/dimensions for {module}: A={A.shape}, B={B.shape}")

    # Delta = SCALE * B @ A = QB @ core @ QA.T.
    # Only tall-thin matrices and 16x16 cores are formed, never a dense update.
    QB, RB = torch.linalg.qr(B, mode="reduced")
    QA, RA = torch.linalg.qr(A.T, mode="reduced")
    core = SCALE * (RB @ RA.T)
    left, singular, right_h = torch.linalg.svd(core, full_matrices=False)
    U = QB @ left
    V = QA @ right_h.T
    delta_stats = spectral_stats(singular, detailed=True)

    gram_b = B.T @ B
    gram_a = A @ A.T
    inner_by_native_channel = SCALE**2 * (gram_b * gram_a).sum(dim=1)
    energy = float(singular.square().sum())
    atom_norms = SCALE * gram_b.diag().clamp_min(0).sqrt() * gram_a.diag().clamp_min(0).sqrt()

    emit(
        "projection_geometry_NON_CAUSAL",
        candidate=key,
        module=module,
        factor_names=pair,
        shapes={"A": list(A.shape), "B": list(B.shape)},
        packet_evidence={
            "selection": selection,
            "operation": "projection_adapter_off",
            "mean_log_odds_gain": gain,
            "per_task_gain_range": [min(task_gains), max(task_gains)],
            "positive_gain_tasks": sum(g > 0 for g in task_gains),
            "fence_first_argmax_count": 0,
            "tasks": 6,
        },
        current_vs_half_strength_source={"A": audit_a, "B": audit_b},
        A_factor_geometry_gauge_dependent=spectral_stats(torch.linalg.svdvals(RA)),
        B_factor_geometry_gauge_dependent=spectral_stats(torch.linalg.svdvals(RB)),
        effective_update_geometry=delta_stats,
        native_channel_geometry_gauge_dependent={
            "atom_norm_sum_over_update_norm": (
                float(atom_norms.sum()) / math.sqrt(energy) if energy > 0 else None
            ),
            # These signed fractions sum to one; they are NOT causal contributions.
            "fraction_of_inner_product_with_total_update": (
                inner_by_native_channel / energy if energy > 0 else None
            ),
        },
        core_svd_relative_reconstruction_error=(
            float(torch.linalg.vector_norm(core - (left * singular) @ right_h))
            / math.sqrt(energy) if energy > 0 else 0.0
        ),
        svd_vs_gram_relative_energy_error=(
            abs(energy - float(inner_by_native_channel.sum())) / energy
            if energy > 0 else 0.0
        ),
    )
    return key, {
        "U": U, "V": V, "s": singular,
        "rank": delta_stats["numerical_rank_at_relative_tolerance"],
        "shape": (out_dim, in_dim),
    }


def subspace_comparison(a, side_a, b, side_b):
    ra, rb = a["rank"], b["rank"]
    X, Y = a[side_a][:, :ra], b[side_b][:, :rb]
    if X.shape[0] != Y.shape[0]:
        raise RuntimeError("Cannot compare different coordinate dimensions")
    if min(ra, rb) == 0:
        return {"ranks": [ra, rb], "principal_cosines": [], "mean_squared_cosine": None}
    overlap = X.T @ Y
    ka, kb = min(4, ra), min(4, rb)
    ea, eb = a["s"][:ra].square(), b["s"][:rb].square()
    covariance_cosine = (
        (overlap.square() * ea[:, None] * eb[None, :]).sum()
        / (torch.linalg.vector_norm(ea) * torch.linalg.vector_norm(eb))
    )
    return {
        "coordinate_dimension": X.shape[0],
        "ranks": [ra, rb],
        "principal_cosines": torch.linalg.svdvals(overlap).clamp(0, 1),
        "mean_squared_cosine": float(overlap.square().sum()) / min(ra, rb),
        "leading_mode_counts": [ka, kb],
        "leading_mode_principal_cosines": torch.linalg.svdvals(
            overlap[:ka, :kb]
        ).clamp(0, 1),
        "energy_covariance_frobenius_cosine": float(covariance_cosine.clamp(0, 1)),
    }


def main():
    emit(
        "scope_and_interpretation",
        source="load_original: saved HALF-STRENGTH scale-0p5 adapter, NOT the prior final adapter",
        packet_source_weight_sha256="2a442ed6a690708869ffcf78c1b8a22856779b8b4a4519e1a80a52c26e5189b0",
        identity_note="Packet identity is quoted, not independently rehashed.",
        effective_update_scale=SCALE,
        additional_half_scaling_applied=False,
        numerical_rank_relative_tolerance=RTOL,
        interpretation=[
            "Positive adapter-off gains demonstrate conditional suppressive adapter contributions "
            "to first-token fence-vs-bare odds on these six tuning prompts; not full format repair.",
            "Whole-layer base-activation patches are compensation points replacing accumulated "
            "states, not isolated evidence of that layer's adapter causing the failure.",
            "Weight spectra, native channels, and subspace overlaps are NON-CAUSAL geometry. "
            "No singular mode has a demonstrated behavioral effect.",
            "Selection uses measured interventions, not fixed early/middle/late formatting roles.",
            "Layer-17-all, layer-35-all, and layer-17-MLP off each still had format=0/6 and strict=0/6.",
        ],
        activation_null_feasibility=(
            "UNMEASURED: no captured X. A B-only constraint is dB@(A@X)=0; "
            "its per-output nullity is 16-rank(A@X). Full rank(A@X) allows no nonzero dB. "
            "Rank(A) alone does not establish rank(A@X)."
        ),
        execution="Read-only factors only; no base/effective dense loads, dense updates, or forward calls.",
    )
    for layer, off_gain, patch_gain, patch_count in [
        (17, 1.562500, 14.598958, 1),
        (35, 1.776042, 40.182292, 6),
        (34, 0.010417, 36.005208, 6),
    ]:
        emit(
            "packet_whole_layer_evidence_NOT_projection_attribution",
            layer=layer,
            adapter_off={"mean_log_odds_gain": off_gain, "fence_argmax_count": 0},
            base_activation_patch_compensation={
                "mean_log_odds_gain": patch_gain, "fence_argmax_count": patch_count
            },
            tasks=6,
        )

    names = tuple(str(name) for name in NAMES)
    records = {}
    for spec in CANDIDATES:
        if time.monotonic() - START > 130:
            emit("budget_stop", next_candidate=f"L{spec[0]}.{spec[2]}")
            break
        try:
            key, record = inspect(names, spec)
            records[key] = record
        except Exception as exc:
            emit("inspection_error", candidate=f"L{spec[0]}.{spec[2]}",
                 error=f"{type(exc).__name__}: {exc}")

    for first, second in [
        ("L17.up_proj", "L17.gate_proj"),
        ("L35.down_proj", "L17.down_proj"),
        ("L35.down_proj", "L34.down_proj"),
    ]:
        if first not in records or second not in records:
            continue
        a, b = records[first], records[second]
        out_overlap = a["U"].T @ b["U"]
        in_overlap = a["V"].T @ b["V"]
        inner = (
            a["s"][:, None] * b["s"][None, :] * out_overlap * in_overlap
        ).sum()
        denominator = torch.linalg.vector_norm(a["s"]) * torch.linalg.vector_norm(b["s"])
        emit(
            "same_shape_comparison_NON_CAUSAL",
            pair=[first, second],
            note="Common coordinate geometry only; cross-layer inputs are not identical activations.",
            input_subspaces=subspace_comparison(a, "V", b, "V"),
            output_subspaces=subspace_comparison(a, "U", b, "U"),
            effective_update_frobenius_cosine=(
                float((inner / denominator).clamp(-1, 1)) if float(denominator) > 0 else None
            ),
        )

    for first in ("L17.up_proj", "L17.gate_proj"):
        second = "L17.down_proj"
        if first in records and second in records:
            emit(
                "MLP_coordinate_interface_NON_CAUSAL",
                output_of=first,
                input_of=second,
                note="Weight-subspace overlap, NOT an activation measurement or gated-MLP Jacobian.",
                geometry=subspace_comparison(records[first], "U", records[second], "V"),
            )

    emit("finished", inspected_modules=len(records),
         elapsed_seconds=time.monotonic() - START,
         persistent_writes=0, dense_updates_materialized=0,
         behavioral_improvement_claimed=False)


with torch.inference_mode():
    main()
