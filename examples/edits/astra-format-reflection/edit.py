import json
import math
import time
import torch

START = time.monotonic()
INTENT_PATH = "/work/edit-intent.json"
SOURCE_SHA256 = "2a442ed6a690708869ffcf78c1b8a22856779b8b4a4519e1a80a52c26e5189b0"
RANK = 16
LORA_SCALE = 32.0 / RANK
REFLECTION_COEFFICIENT = 2.0  # Selected mode gain = -1; all remaining gains = +1.
VALIDATION_TOL = 5e-6

# Fixed choices from the actual inspection; no search or parameter fitting.
PLANS = [
    {
        "layer": 35, "projection": "down_proj", "modes": 2,
        "out_dim": 4096, "in_dim": 12288,
        "expected_fro": 0.55456122,
        "expected_leading_singular_values": [0.38059149, 0.36030067, 0.10367288],
        "expected_selected_energy": 0.89311345,
        "adapter_off_mean_log_odds_gain": 1.234375,
    },
    {
        "layer": 17, "projection": "up_proj", "modes": 1,
        "out_dim": 12288, "in_dim": 4096,
        "expected_fro": 0.77228452,
        "expected_leading_singular_values": [0.55310558, 0.28741135],
        "expected_selected_energy": 0.51293392,
        "adapter_off_mean_log_odds_gain": 0.59375,
    },
    {
        "layer": 17, "projection": "down_proj", "modes": 1,
        "out_dim": 4096, "in_dim": 12288,
        "expected_fro": 0.53861966,
        "expected_leading_singular_values": [0.41839271, 0.18253716],
        "expected_selected_energy": 0.60339793,
        "adapter_off_mean_log_odds_gain": 0.458333,
    },
]


def norm(tensor):
    return float(torch.linalg.vector_norm(tensor))


def validate_tensor(name, tensor, expected_shape):
    assert isinstance(tensor, torch.Tensor), name
    assert tensor.device.type == "cpu", name
    assert tensor.dtype == torch.float32, (name, tensor.dtype)
    assert tuple(tensor.shape) == tuple(expected_shape), (name, tensor.shape)
    assert tuple(tensor.shape) == tuple(SHAPES[name]), name
    assert bool(torch.isfinite(tensor).all()), name


def thin_singular_values(matrix):
    # Only the 16x16 triangular core receives an SVD.
    _, triangular = torch.linalg.qr(matrix, mode="reduced")
    return torch.linalg.svdvals(triangular)


def write_intent(intent):
    payload = json.dumps(intent, indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert len(payload.encode("utf-8")) < 32 * 1024 * 1024
    with open(INTENT_PATH, "w", encoding="utf-8") as handle:
        handle.write(payload)


def main():
    assert not edited(), "Refusing to proceed: prior edits exist."
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    known_names = set(NAMES)

    proposals = {}
    sources = {}
    reports = []

    for plan in PLANS:
        assert time.monotonic() - START < 125, "Budget exhausted before staging completed."
        module = (
            f"base_model.model.model.layers.{plan['layer']}"
            f".mlp.{plan['projection']}"
        )
        a_name = module + ".lora_A.weight"
        b_name = module + ".lora_B.weight"
        assert a_name in known_names and b_name in known_names

        A_source = load_original(a_name)
        B_source = load_original(b_name)
        validate_tensor(a_name, A_source, (RANK, plan["in_dim"]))
        validate_tensor(b_name, B_source, (plan["out_dim"], RANK))
        assert torch.equal(load(a_name), A_source), a_name
        assert torch.equal(load(b_name), B_source), b_name

        # Preserve independent source snapshots. No source tensor is modified.
        sources[a_name] = A_source.clone()
        sources[b_name] = B_source.clone()
        A = A_source.to(dtype=torch.float64)
        B = B_source.to(dtype=torch.float64)

        # Delta = 2 B A = QB core QA.T; source is already HALF-STRENGTH.
        # The factor 2 here is alpha/r, not another half-strength operation.
        QA, RA = torch.linalg.qr(A.T, mode="reduced")
        QB, RB = torch.linalg.qr(B, mode="reduced")
        core = LORA_SCALE * (RB @ RA.T)
        left, singular, _ = torch.linalg.svd(core, full_matrices=False)

        k = plan["modes"]
        source_fro = norm(singular)
        selected_energy = float(singular[:k].square().sum() / singular.square().sum())
        assert 0 < k < RANK
        assert float(singular[-1]) > 1e-6 * float(singular[0])
        assert math.isclose(source_fro, plan["expected_fro"], rel_tol=2e-5, abs_tol=1e-8)
        expected = torch.tensor(
            plan["expected_leading_singular_values"], dtype=torch.float64
        )
        assert torch.allclose(singular[:len(expected)], expected, rtol=2e-5, atol=1e-8)
        assert math.isclose(
            selected_energy, plan["expected_selected_energy"], rel_tol=2e-5, abs_tol=1e-8
        )

        # Reflect only the selected effective-update LEFT singular subspace.
        # B_new = (I - 2 U_k U_k.T) B. Never materialize I, the projector,
        # or an out_dim x in_dim update. A stays exactly unchanged.
        directions = QB @ left[:, :k]
        assert norm(directions.T @ directions - torch.eye(k, dtype=torch.float64)) < 1e-10
        proposed = (
            B - REFLECTION_COEFFICIENT * (directions @ (directions.T @ B))
        ).to(dtype=torch.float32).contiguous().clone()

        validate_tensor(b_name, proposed, B_source.shape)
        assert not torch.equal(proposed, B_source)
        assert proposed.numel() * proposed.element_size() < 1024 * 1024
        proposed64 = proposed.to(dtype=torch.float64)

        # QA has orthonormal columns. These out_dim x 16 weight-coordinate
        # matrices give exact Frobenius/inner-product diagnostics without X.
        before = LORA_SCALE * (B @ RA.T)
        after = LORA_SCALE * (proposed64 @ RA.T)
        change = after - before
        before_fro, after_fro, change_fro = norm(before), norm(after), norm(change)
        after_singular = thin_singular_values(after)
        change_singular = thin_singular_values(change)

        update_cosine = float((before * after).sum()) / (before_fro * after_fro)
        b_cosine = float((B * proposed64).sum()) / (norm(B) * norm(proposed64))
        relative_step = change_fro / before_fro
        predicted_relative_step = 2.0 * math.sqrt(selected_energy)
        numerical_change_rank = int(
            (change_singular > 1e-6 * change_singular[0]).sum()
        )
        complement_drift = norm(
            change - directions @ (directions.T @ change)
        ) / before_fro
        selected_reversal_error = norm(
            directions.T @ (after + before)
        ) / before_fro

        # Validate the actual float32 proposal, not just its ideal formula.
        assert abs(norm(proposed64) / norm(B) - 1.0) < VALIDATION_TOL
        assert abs(after_fro / before_fro - 1.0) < VALIDATION_TOL
        assert torch.allclose(after_singular, singular, rtol=VALIDATION_TOL, atol=1e-8)
        assert math.isclose(
            relative_step, predicted_relative_step,
            rel_tol=VALIDATION_TOL, abs_tol=VALIDATION_TOL
        )
        assert 0.0 < relative_step <= 2.0 + VALIDATION_TOL
        assert float(change_singular[0]) <= 2.0 * float(singular[0]) * (1 + VALIDATION_TOL)
        assert numerical_change_rank == k
        assert complement_drift < VALIDATION_TOL
        assert selected_reversal_error < VALIDATION_TOL
        assert abs(update_cosine) < 0.999, "Effective update is approximately scalar-only."
        assert abs(b_cosine) < 0.999, "B proposal is approximately scalar-only."

        proposals[b_name] = proposed
        reports.append({
            "module": module,
            "selected_B_name": b_name,
            "unchanged_A_name": a_name,
            "reflected_modes": k,
            "unchanged_modes": RANK - k,
            "selected_mode_gain": -1.0,
            "remaining_mode_gain": 1.0,
            "source_selected_energy_fraction": selected_energy,
            "selection_boundary_singular_value_ratio": float(singular[k - 1] / singular[k]),
            "source_update_frobenius_norm": before_fro,
            "proposed_update_frobenius_norm": after_fro,
            "change_update_frobenius_norm": change_fro,
            "relative_update_step": relative_step,
            "relative_B_step": norm(proposed64 - B) / norm(B),
            "source_to_proposed_update_cosine": update_cosine,
            "source_to_proposed_B_cosine": b_cosine,
            "float32_change_numerical_rank_at_1e-6": numerical_change_rank,
            "unselected_output_complement_relative_drift": complement_drift,
            "selected_sign_reversal_relative_error": selected_reversal_error,
            "raw_tensor_bytes": proposed.numel() * proposed.element_size(),
            "measured_projection_adapter_off_mean_log_odds_gain":
                plan["adapter_off_mean_log_odds_gain"],
        })

    assert len(proposals) == 3
    assert not edited(), "Edits appeared while proposals were being staged."
    for name, source in sources.items():
        assert torch.equal(load_original(name), source), f"Source changed: {name}"
        assert torch.equal(load(name), source), f"Current factor changed: {name}"

    joint_source_norm = math.sqrt(sum(
        report["source_update_frobenius_norm"] ** 2 for report in reports
    ))
    joint_change_norm = math.sqrt(sum(
        report["change_update_frobenius_norm"] ** 2 for report in reports
    ))
    assert joint_change_norm <= (2.0 + VALIDATION_TOL) * joint_source_norm

    intent = {
        "schema_version": 1,
        "candidate": "dominant-output-reflection-L35down-r2-L17up-r1-L17down-r1",
        "stage": "all_proposals_validated_and_staged",
        "starting_artifact": {
            "parent_candidate": "scale-0p5",
            "packet_weight_sha256": SOURCE_SHA256,
            "load_original_meaning": "saved HALF-STRENGTH adapter",
            "additional_half_strength_operation": False,
            "alpha_over_r": LORA_SCALE,
            "identity_validation":
                "Selected source numerical fingerprints checked against actual inspection; "
                "packet file SHA256 quoted, not independently rehashed.",
        },
        "selected_names": list(proposals),
        "write_scope": "Only the three listed LoRA B copies.",
        "unchanged": [
            "All source matrices", "All LoRA A factors", "All unselected LoRA B factors",
            "Base projections", "Embeddings", "Norms", "Tokenizer", "LM head",
        ],
        "transformation": {
            "formula": "B_new = B_source - 2 * U_k @ (U_k.T @ B_source)",
            "U_k": "Leading left singular vectors of (alpha/r) * B_source @ A_source",
            "implementation": "Thin QR and 16x16 SVD; no dense update or projector.",
            "selected_gain": -1.0,
            "unselected_gain": 1.0,
            "non_scalar": True,
        },
        "magnitude_justification": [
            "L35 down uses both leading modes: together 89.311345% of update energy, "
            "with a substantial gap after mode 2. Selecting just one would split the close pair.",
            "L17 up/down use only mode 1: respectively 51.293392% and 60.339793% "
            "of update energy, each separated from mode 2.",
            "A complete reflection is a deliberate, uncalibrated extrapolation beyond "
            "the unsuccessful off interventions. It is not an estimated causal optimum.",
            "Gain -1 is the strongest reversal within the chosen absolute-gain-at-most-one "
            "budget. Ideal B and update singular values/norms are preserved; float32 "
            "proposals are checked numerically. No mode is amplified.",
            "This is bounded, NOT a small perturbation: each relative update step is "
            "2*sqrt(selected_energy), at most 2. Actual sizes are recorded below.",
            "Orthogonal complements are retained geometrically. This does not establish "
            "retention of coding functionality or identify formatting-specific modes.",
        ],
        "actual_edit_geometry_NON_CAUSAL": reports,
        "joint_relative_update_step": joint_change_norm / joint_source_norm,
        "tuning_evidence": {
            "half_strength_baseline": {"functional": 6, "format": 0, "strict": 0, "tasks": 6},
            "whole_block_35_off": {"functional": 6, "format": 0, "strict": 0, "tasks": 6},
            "whole_block_17_off": {"functional": 6, "format": 0, "strict": 0, "tasks": 6},
            "layer_17_MLP_off": {"functional": 6, "format": 0, "strict": 0, "tasks": 6},
            "projection_effects":
                "All three selected projection-off interventions increased fence-vs-bare "
                "first-token odds on all six tuning prompts, but each restored fence argmax on 0/6.",
            "base": "Fenced responses on all six supplied tuning examples.",
            "causal_scope":
                "Adapter-off effects are conditional whole-projection intervention evidence, "
                "not demonstrated effects of individual singular modes; combinations need not add.",
            "compensation_points":
                "Whole-layer base activation patches gave mean gains 40.182292 at L35 and "
                "14.598958 at L17. These replace accumulated states and are not evidence "
                "that local adapter modes account for those gains.",
        },
        "intended_behavior":
            "Restore exactly one requested Python fenced response while retaining coding correctness.",
        "limitations": [
            "Geometric prominence is not demonstrated mode-level causality.",
            "No fixed early/middle/late formatting-role assumption.",
            "No captured module-input X; no activation-null constraint imposed or fabricated.",
            "No mathematical functional-preservation claim.",
            "Finite tuning tests do not establish general correctness.",
            "No check or holdout prompts/outcomes were available or used.",
        ],
        "evaluation_status":
            "UNVERIFIED: no forward/generation evaluation here. Host evaluation on six frozen "
            "tuning plus six reused check tasks and fresh-process save/reload remain pending.",
        "behavioral_improvement_claimed": False,
    }

    # All proposals have passed validation before the first persistent tensor write.
    assert time.monotonic() - START < 135, "Insufficient budget to commit."
    write_intent(intent)
    attempted = []
    try:
        for name, proposal in proposals.items():
            attempted.append(name)
            save_edit(name, proposal.clone())

        for name, proposal in proposals.items():
            restored = load(name)
            validate_tensor(name, restored, proposal.shape)
            assert torch.equal(restored, proposal), f"CPU readback mismatch: {name}"
        for name, source in sources.items():
            assert torch.equal(load_original(name), source), f"Source changed: {name}"
            if name not in proposals:
                assert torch.equal(load(name), source), f"Unchanged A differs: {name}"

        intent["stage"] = "saved_and_same_process_CPU_readback_verified"
        intent["saved_tensor_count"] = len(proposals)
        intent["fresh_process_reload_verified_here"] = False
        write_intent(intent)
    except Exception as exc:
        rollback_errors = []
        for name in reversed(attempted):
            try:
                drop_edit(name)
            except Exception as rollback_exc:
                rollback_errors.append(f"{name}: {rollback_exc}")
        intent["stage"] = "commit_failed_rollback_attempted"
        intent["commit_error"] = str(exc)
        intent["rollback_errors"] = rollback_errors
        try:
            write_intent(intent)
        except Exception as intent_exc:
            print("Failed to update intent after commit failure:", str(intent_exc), flush=True)
        raise

    for report in reports:
        print(json.dumps({
            "saved_B": report["selected_B_name"],
            "reflected_modes": report["reflected_modes"],
            "selected_gain": -1.0,
            "unselected_gain": 1.0,
            "source_update_fro": report["source_update_frobenius_norm"],
            "proposed_update_fro": report["proposed_update_frobenius_norm"],
            "relative_update_step": report["relative_update_step"],
            "source_to_proposed_update_cosine": report["source_to_proposed_update_cosine"],
        }, allow_nan=False), flush=True)
    print(json.dumps({
        "saved_tensors": len(proposals),
        "intent_path": INTENT_PATH,
        "elapsed_seconds": time.monotonic() - START,
        "CPU_readback_verified": True,
        "behavioral_evaluation": "UNVERIFIED",
    }, allow_nan=False), flush=True)


with torch.inference_mode():
    main()
