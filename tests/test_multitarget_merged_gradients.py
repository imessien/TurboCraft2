# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
# Governed by the Ariax Bio Source-Available License 1.0 (see LICENSE).
"""Unit tests for simultaneous merged-gradient multitarget stages (screen, refine, anneal)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bindcraft import selfcheck
from bindcraft.loss import DesignLoss
from bindcraft.preflight import CampaignPreflightError, preflight_campaign, target_rotation_problems
from bindcraft.protein import ATOM_INDEX, Protein, ResidueFlags, StructurePrediction
from bindcraft.sequence_optimization import (
    LogitSequenceOptimizer,
    OneHotSequenceOptimizer,
    SequenceAnnealingOptimizer,
    normalize_sequence_gradient,
)
from bindcraft.settings import (
    MERGED_GRADIENT_STAGES,
    BinderDesignSettings,
    BinderSettings,
    TargetSettings,
    build_design_settings,
    load_settings,
    merged_gradient_sequence_updates,
    merged_gradient_stages,
    merged_gradient_targets,
    resolve_merged_gradient_stages,
)
from bindcraft.target_schedule import (
    FIXED_CADENCE,
    OBJECTIVE_GATED,
    FixedTargetSchedule,
    MixedDesignSchedule,
    MultitargetSchedule,
    build_design_schedule,
    build_target_schedule,
)
from bindcraft.trajectory import build_stage_plan, run_gradient_design_stage
from bindcraft.trajectory_output import TrajectoryRecorder


def _make_protein(length: int, flag: ResidueFlags, seed: int = 0) -> Protein:
    seq = jnp.zeros((length, 20), dtype=jnp.float32)
    if flag == ResidueFlags.DESIGN:
        seq = jax.random.normal(jax.random.PRNGKey(seed), (length, 20), dtype=jnp.float32) * 0.01
    return Protein(
        sequence=seq,
        atoms=jnp.zeros((length, len(ATOM_INDEX), 3), dtype=jnp.float32),
        atom_mask=jnp.ones((length, len(ATOM_INDEX)), dtype=bool),
        flags=jnp.full((length,), int(flag), dtype=jnp.uint8),
        residue_index=jnp.arange(1, length + 1, dtype=jnp.int32),
    )


def _make_design_settings(targets: list[TargetSettings], extra: dict | None = None) -> BinderDesignSettings:
    settings = {
        "screen_steps": 40,
        "refine_steps": 20,
        "anneal_steps": 30,
        "harden_steps": 5,
        "mutate_steps": 0,
        **(extra or {}),
    }
    return BinderDesignSettings(
        targets=targets,
        binder=BinderSettings(lengths=(16,)),
        settings=settings,
    )


def _two_targets() -> list[TargetSettings]:
    return [
        TargetSettings(name="TNFR1", path="tnfr1.pdb", chains="A", weight=1.0),
        TargetSettings(name="p75NTR", path="p75ntr.pdb", chains="A", weight=1.5),
    ]


def _make_prediction(protein_complex: dict[str, Protein], iptm: float, ptm: float = 0.7) -> StructurePrediction:
    n_res = sum(len(chain) for chain in protein_complex.values())
    return StructurePrediction(
        protein_complex=protein_complex,
        metrics={
            "iptm": jnp.asarray(iptm, dtype=jnp.float32),
            "ptm": jnp.asarray(ptm, dtype=jnp.float32),
            "plddt": jnp.full((n_res,), 0.85, dtype=jnp.float32),
        },
    )


class _RecordingDiffModel:
    """Deterministic differentiable predictor recording every target call and input sequence."""

    def __init__(self, target_grads: dict[str, jax.Array], iptm_fn=None):
        self.target_grads = target_grads
        self.iptm_fn = iptm_fn or (lambda name, call_idx, seq: 0.45)
        self.calls: list[tuple[str, np.ndarray]] = []
        self.num_recycle = 1
        self.dropout = False
        self.models = ("model_1_multimer_v3",)

    def sequence_gradients(self, protein_states, losses, **kwargs):
        assert len(protein_states) == 1, f"expected 1 active target state, got {list(protein_states)}"
        name = next(iter(protein_states))
        comp = protein_states[name]
        seq_np = np.asarray(comp["binder"].sequence, dtype=np.float32).copy()
        call_idx = len(self.calls)
        self.calls.append((name, seq_np))
        iptm = float(self.iptm_fn(name, call_idx, seq_np))
        pred = _make_prediction(comp, iptm=iptm)
        grad = {"binder": self.target_grads[name]}
        return {name: pred}, grad, jnp.asarray(1.0 - iptm, dtype=jnp.float32)


class TestMergedGradientSettingsAndPreflight(unittest.TestCase):
    def test_no_shadowed_api_names(self):
        self.assertEqual(selfcheck.shadowed_api_names(), ())

    def test_load_settings_accepts_merged_gradient_stages(self):
        loaded = load_settings({"multitarget_merged_gradient_stages": ["screen", "refine", "anneal"]})
        self.assertEqual(loaded["multitarget_merged_gradient_stages"], ["screen", "refine", "anneal"])

    def test_default_and_custom_merged_gradient_stages(self):
        ds_two = _make_design_settings(_two_targets())
        self.assertEqual(merged_gradient_stages(ds_two), MERGED_GRADIENT_STAGES)
        self.assertEqual(merged_gradient_stages(ds_two), ("screen", "refine", "anneal"))
        self.assertEqual(merged_gradient_targets(ds_two, "screen"), 2)
        self.assertEqual(merged_gradient_targets(ds_two, "refine"), 2)
        self.assertEqual(merged_gradient_targets(ds_two, "anneal"), 2)
        self.assertEqual(merged_gradient_targets(ds_two, "harden"), 1)

        ds_single = _make_design_settings([_two_targets()[0]])
        self.assertEqual(merged_gradient_stages(ds_single), ())
        self.assertEqual(merged_gradient_targets(ds_single, "screen"), 1)

        ds_disabled = _make_design_settings(_two_targets(), {"multitarget_merged_gradients": False})
        self.assertEqual(merged_gradient_stages(ds_disabled), ())
        self.assertEqual(merged_gradient_targets(ds_disabled, "anneal"), 1)

        ds_null_flag = _make_design_settings(_two_targets(), {"multitarget_merged_gradients": None})
        self.assertEqual(merged_gradient_stages(ds_null_flag), ("screen", "refine", "anneal"))

        ds_legacy = _make_design_settings(_two_targets(), {"multitarget_merged_gradient_stages": ["anneal"]})
        self.assertEqual(merged_gradient_stages(ds_legacy), ("anneal",))
        self.assertEqual(merged_gradient_targets(ds_legacy, "screen"), 1)
        self.assertEqual(merged_gradient_targets(ds_legacy, "anneal"), 2)

        ds_comma = _make_design_settings(_two_targets(), {"multitarget_merged_gradient_stages": "screen, refine, screen"})
        self.assertEqual(merged_gradient_stages(ds_comma), ("screen", "refine"))

        ds_empty_list = _make_design_settings(_two_targets(), {"multitarget_merged_gradient_stages": []})
        self.assertEqual(merged_gradient_stages(ds_empty_list), ())

        ds_empty_str = _make_design_settings(_two_targets(), {"multitarget_merged_gradient_stages": ""})
        self.assertEqual(merged_gradient_stages(ds_empty_str), ())

    def test_invalid_merged_gradient_stages_rejected(self):
        for bad in (["mutate"], ["screen", "bogus"], [""], 123, True, {"screen": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_merged_gradient_stages({"multitarget_merged_gradient_stages": bad})
                with self.assertRaises(ValueError):
                    build_design_settings(
                        {
                            "targets": [{"name": "TNFR1", "target_path": "tnfr1.pdb"}],
                            "binder_lengths": [16],
                            "multitarget_merged_gradient_stages": bad,
                        }
                    )

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(CampaignPreflightError):
                preflight_campaign(
                    {
                        "targets": [{"name": "TNFR1", "target_path": "tnfr1.pdb"}],
                        "binder_lengths": [16],
                        "multitarget_merged_gradient_stages": ["bogus"],
                    },
                    tmpdir,
                )

    def test_merged_gradient_sequence_updates_budgets(self):
        ds_seq = _make_design_settings(_two_targets(), {"multitarget_merged_gradient_budget": "sequence_updates"})
        self.assertEqual(
            merged_gradient_sequence_updates(ds_seq),
            {"screen": 40, "refine": 20, "anneal": 30, "harden": 5},
        )

        ds_calls = _make_design_settings(_two_targets(), {"multitarget_merged_gradient_budget": "model_calls"})
        self.assertEqual(
            merged_gradient_sequence_updates(ds_calls),
            {"screen": 20, "refine": 10, "anneal": 15, "harden": 5},
        )

        ds_calls_legacy = _make_design_settings(
            _two_targets(),
            {"multitarget_merged_gradient_budget": "model_calls", "multitarget_merged_gradient_stages": ["anneal"]},
        )
        self.assertEqual(
            merged_gradient_sequence_updates(ds_calls_legacy),
            {"screen": 40, "refine": 20, "anneal": 15, "harden": 5},
        )

        ds_calls_disabled = _make_design_settings(
            _two_targets(),
            {"multitarget_merged_gradient_budget": "model_calls", "multitarget_merged_gradients": False},
        )
        self.assertEqual(
            merged_gradient_sequence_updates(ds_calls_disabled),
            {"screen": 40, "refine": 20, "anneal": 30, "harden": 5},
        )

    def test_preflight_target_rotation_problems(self):
        ds_ok = _make_design_settings(
            _two_targets(),
            {"screen_steps": 1, "refine_steps": 1, "anneal_steps": 1, "harden_steps": 2},
        )
        self.assertEqual(target_rotation_problems(ds_ok), [])

        ds_starved_harden = _make_design_settings(
            _two_targets(),
            {"screen_steps": 1, "refine_steps": 1, "anneal_steps": 1, "harden_steps": 1},
        )
        problems = target_rotation_problems(ds_starved_harden)
        self.assertEqual(len(problems), 1)
        self.assertIn("harden_steps 1", problems[0])
        self.assertNotIn("screen_steps", problems[0])

        ds_harden_merged = _make_design_settings(
            _two_targets(),
            {
                "screen_steps": 1,
                "refine_steps": 1,
                "anneal_steps": 1,
                "harden_steps": 1,
                "multitarget_merged_gradient_stages": ["screen", "refine", "anneal", "harden"],
            },
        )
        self.assertEqual(target_rotation_problems(ds_harden_merged), [])

        ds_non_merged_starved = _make_design_settings(
            _two_targets(),
            {
                "screen_steps": 1,
                "refine_steps": 2,
                "anneal_steps": 2,
                "harden_steps": 2,
                "multitarget_merged_gradients": False,
            },
        )
        non_merged_problems = target_rotation_problems(ds_non_merged_starved)
        self.assertEqual(len(non_merged_problems), 1)
        self.assertIn("screen_steps 1", non_merged_problems[0])

        ds_model_calls_one = _make_design_settings(
            _two_targets(),
            {
                "screen_steps": 2,
                "refine_steps": 2,
                "anneal_steps": 2,
                "harden_steps": 2,
                "multitarget_merged_gradient_budget": "model_calls",
            },
        )
        self.assertEqual(target_rotation_problems(ds_model_calls_one), [])


class TestMultitargetScheduleAndTrajectory(unittest.TestCase):
    def _build_states(self):
        binder = _make_protein(8, ResidueFlags.DESIGN, seed=7)
        t_tnfr1 = _make_protein(10, ResidueFlags.TEMPLATE, seed=1)
        t_p75 = _make_protein(12, ResidueFlags.TEMPLATE, seed=2)
        states = {
            "TNFR1": {"binder": binder, "target_TNFR1": t_tnfr1},
            "p75NTR": {"binder": binder, "target_p75NTR": t_p75},
        }
        return states, t_tnfr1, t_p75

    def test_restart_for_stage_resets_cursor_and_transitions(self):
        states, t_tnfr1, t_p75 = self._build_states()
        ds = _make_design_settings(_two_targets())
        sched = build_target_schedule(ds, states, iterations=2, design_stage="screen")
        self.assertIsInstance(sched, MultitargetSchedule)
        self.assertTrue(sched.merged_target_gradients)
        self.assertIs(sched.target_transition, FIXED_CADENCE)
        self.assertEqual(sched.rounds_before_target_swap(), 1)

        # Simulate completing 2 merged updates (4 calls): ends with active_target_index == 1 (p75NTR).
        preds = None
        visited = []
        ready_flags = []
        while not sched.is_complete(preds):
            active = sched.select_protein_states(states, preds)
            name = next(iter(active))
            visited.append(name)
            preds = {name: _make_prediction(active[name], iptm=0.3)}
            ready = sched.should_update_sequence(active, preds, {})
            ready_flags.append(ready)
            if ready:
                sched.record_sequence_update()

        self.assertEqual(visited, ["TNFR1", "p75NTR", "TNFR1", "p75NTR"])
        self.assertEqual(ready_flags, [False, True, False, True])
        self.assertEqual(sched.active_target_index, 1)
        self.assertEqual(set(sched.stage_peak_predictions), {"TNFR1", "p75NTR"})

        # Restart into refine (merged=True): cursor, counters, and peak caches reset to TNFR1 (index 0).
        sched.restart_for_stage(3, {"TNFR1": t_tnfr1, "p75NTR": t_p75}, merged_target_gradients=True)
        self.assertEqual(sched.active_target_index, 0)
        self.assertEqual(sched.rotated_target_index, 0)
        self.assertEqual(sched.iterations_on_target, 0)
        self.assertEqual(sched.rounds_since_detarget_check, 0)
        self.assertEqual(sched.detarget_position, 0)
        self.assertEqual(sched.completed_sequence_updates, 0)
        self.assertEqual(sched.stage_peak_predictions, {})
        self.assertEqual(sched.latest_stage_predictions, {})
        self.assertEqual(sched.targets_in_accumulated_gradient, set())
        self.assertIs(sched.target_transition, FIXED_CADENCE)
        first_refine = sched.select_protein_states(states, None)
        self.assertEqual(list(first_refine), ["TNFR1"])

        # Restart into harden (merged=False) with updated wild-type targets.
        wt_tnfr1 = t_tnfr1.replace(residue_index=t_tnfr1.residue_index + 100)
        wt_p75 = t_p75.replace(residue_index=t_p75.residue_index + 100)
        sched.restart_for_stage(4, {"TNFR1": wt_tnfr1, "p75NTR": wt_p75}, merged_target_gradients=False)
        self.assertFalse(sched.merged_target_gradients)
        self.assertIs(sched.target_transition, OBJECTIVE_GATED)
        self.assertEqual(sched.active_target_index, 0)
        first_harden = sched.select_protein_states(states, None)
        self.assertEqual(list(first_harden), ["TNFR1"])
        np.testing.assert_array_equal(
            np.asarray(first_harden["TNFR1"]["target_TNFR1"].residue_index),
            np.asarray(wt_tnfr1.residue_index),
        )

    def test_restart_for_stage_with_leading_detarget(self):
        binder = _make_protein(8, ResidueFlags.DESIGN, seed=11)
        t_off = _make_protein(9, ResidueFlags.TEMPLATE, seed=3)
        t_tnfr1 = _make_protein(10, ResidueFlags.TEMPLATE, seed=4)
        t_p75 = _make_protein(12, ResidueFlags.TEMPLATE, seed=5)
        targets = {"TrkA": t_off, "TNFR1": t_tnfr1, "p75NTR": t_p75}
        objectives = {"TrkA": "detarget", "TNFR1": "target", "p75NTR": "target"}
        states = {
            "TrkA": {"binder": binder, "target_TrkA": t_off},
            "TNFR1": {"binder": binder, "target_TNFR1": t_tnfr1},
            "p75NTR": {"binder": binder, "target_p75NTR": t_p75},
        }
        sched = MultitargetSchedule(targets, objectives, iterations=1, merged_target_gradients=True)
        preds = None
        visited = []
        while not sched.is_complete(preds):
            active = sched.select_protein_states(states, preds)
            name = next(iter(active))
            visited.append(name)
            preds = {name: _make_prediction(active[name], iptm=0.2)}
            if sched.should_update_sequence(active, preds, {}):
                sched.record_sequence_update()
        self.assertEqual(visited, ["TrkA", "TNFR1", "p75NTR"])

        # Switching to non-merged harden must start at first binding target (TNFR1, index 1), not detarget.
        sched.restart_for_stage(4, targets, merged_target_gradients=False)
        self.assertEqual(sched.active_target_index, 1)
        self.assertEqual(sched.rotated_target_index, 1)
        self.assertEqual(sched.detarget_position, 0)
        self.assertEqual(list(sched.select_protein_states(states, None)), ["TNFR1"])

    def test_merged_gradient_stage_updates_simultaneously_and_records_all_targets(self):
        states, t_tnfr1, t_p75 = self._build_states()
        g_tnfr1 = jnp.zeros((8, 20), dtype=jnp.float32).at[:, 0].set(1.0)
        g_p75 = jnp.zeros((8, 20), dtype=jnp.float32).at[:, 1].set(1.5)
        model = _RecordingDiffModel(
            {"TNFR1": g_tnfr1, "p75NTR": g_p75},
            iptm_fn=lambda name, idx, seq: 0.35 if name == "TNFR1" else 0.42,
        )
        sched = MultitargetSchedule(
            {"TNFR1": t_tnfr1, "p75NTR": t_p75},
            {"TNFR1": "target", "p75NTR": "target"},
            iterations=3,
            merged_target_gradients=True,
        )
        opt = LogitSequenceOptimizer(iterations=3, start_softmax_weight=0.0, end_softmax_weight=0.9, learning_rate=0.1)
        losses = {
            "l_tnfr1": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.0, frozenset({"TNFR1"})),
            "l_p75": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.5, frozenset({"p75NTR"})),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = TrajectoryRecorder(str(Path(tmpdir) / "traj"), keep_frames=False, keep_sequences=False)
            recorder.design_stage = "screen"
            out_states, out_preds = run_gradient_design_stage(
                states,
                model,
                losses,
                opt,
                sched,
                record_sequence_update=recorder,
                select_best_round=False,
            )
            rows = recorder.metric_rows

        # 3 sequence updates * 2 targets = 6 model calls in alternating pairs on identical pre-update sequences.
        self.assertEqual([name for name, _ in model.calls], ["TNFR1", "p75NTR"] * 3)
        for upd in range(3):
            np.testing.assert_array_equal(model.calls[2 * upd][1], model.calls[2 * upd + 1][1])
        self.assertFalse(np.allclose(model.calls[0][1], model.calls[2][1]))

        # First step must follow exact normalized(g_TNFR1 + g_p75) direction (preserving 1.0 : 1.5 target weight ratio).
        expected_grad = normalize_sequence_gradient(g_tnfr1 + g_p75)
        expected_seq_1 = np.asarray(states["TNFR1"]["binder"].sequence) - 0.1 * np.asarray(expected_grad)
        np.testing.assert_allclose(model.calls[2][1], expected_seq_1, atol=1e-5)

        # Recorder must have 3 rows, each containing BOTH TNFR1 and p75NTR metrics simultaneously.
        self.assertEqual(len(rows), 3)
        for i, row in enumerate(rows, start=1):
            self.assertEqual(row["phase"], "screen")
            self.assertEqual(row["round"], i)
            self.assertAlmostEqual(row["TNFR1.iptm"], 0.35, places=5)
            self.assertAlmostEqual(row["p75NTR.iptm"], 0.42, places=5)

        # Returned winning predictions must include both targets and synchronized binder sequences.
        self.assertEqual(set(out_preds), {"TNFR1", "p75NTR"})
        np.testing.assert_array_equal(
            np.asarray(out_states["TNFR1"]["binder"].sequence),
            np.asarray(out_states["p75NTR"]["binder"].sequence),
        )

    def test_select_filtered_round_never_evaluates_stale_chimera_in_merged_mode(self):
        states, t_tnfr1, t_p75 = self._build_states()
        g_tnfr1 = jnp.ones((8, 20), dtype=jnp.float32) * 0.2
        g_p75 = jnp.ones((8, 20), dtype=jnp.float32) * 0.3

        # Update 1 (calls 0,1): TNFR1 fails (0.1), p75NTR passes (0.8).
        # Update 2 (calls 2,3): TNFR1 passes (0.8), p75NTR fails (0.1).
        # A stale chimera on call 2 would falsely pair TNFR1(seq_1)=0.8 with p75NTR(seq_0)=0.8!
        iptm_schedule = [0.1, 0.8, 0.8, 0.1]
        model = _RecordingDiffModel(
            {"TNFR1": g_tnfr1, "p75NTR": g_p75},
            iptm_fn=lambda name, idx, seq: iptm_schedule[idx],
        )
        sched = MultitargetSchedule(
            {"TNFR1": t_tnfr1, "p75NTR": t_p75},
            {"TNFR1": "target", "p75NTR": "target"},
            iterations=2,
            merged_target_gradients=True,
        )
        opt = LogitSequenceOptimizer(iterations=2, start_softmax_weight=0.0, end_softmax_weight=0.9)
        losses = {
            "l_tnfr1": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.0, frozenset({"TNFR1"})),
            "l_p75": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.5, frozenset({"p75NTR"})),
        }

        seen_filter_calls: list[dict[str, float]] = []

        def both_pass(round_states, preds):
            seen_filter_calls.append({k: round(float(v.metrics["iptm"]), 4) for k, v in preds.items()})
            return (
                "TNFR1" in preds
                and "p75NTR" in preds
                and float(preds["TNFR1"].metrics["iptm"]) >= 0.5
                and float(preds["p75NTR"].metrics["iptm"]) >= 0.5
            )

        out_states, _ = run_gradient_design_stage(
            states,
            model,
            losses,
            opt,
            sched,
            select_best_round=False,
            select_filtered_round=both_pass,
        )

        # Filter must only be evaluated once per complete merged update (2 times, never on partial sub-steps).
        self.assertEqual(seen_filter_calls, [{"TNFR1": 0.1, "p75NTR": 0.8}, {"TNFR1": 0.8, "p75NTR": 0.1}])
        # Because neither update passed both targets, returned states must be the final post-update states (not seq_1).
        self.assertFalse(np.allclose(np.asarray(out_states["TNFR1"]["binder"].sequence), model.calls[2][1]))

        # Positive case: update 1 genuinely passes both targets, update 2 fails -> winning state must be seq_0 with both preds.
        iptm_pass = [0.7, 0.8, 0.2, 0.2]
        model_pass = _RecordingDiffModel(
            {"TNFR1": g_tnfr1, "p75NTR": g_p75},
            iptm_fn=lambda name, idx, seq: iptm_pass[idx],
        )
        sched_pass = MultitargetSchedule(
            {"TNFR1": t_tnfr1, "p75NTR": t_p75},
            {"TNFR1": "target", "p75NTR": "target"},
            iterations=2,
            merged_target_gradients=True,
        )
        opt_pass = LogitSequenceOptimizer(iterations=2, start_softmax_weight=0.0, end_softmax_weight=0.9)
        win_states, win_preds = run_gradient_design_stage(
            states,
            model_pass,
            losses,
            opt_pass,
            sched_pass,
            select_best_round=False,
            select_filtered_round=both_pass,
        )
        np.testing.assert_array_equal(np.asarray(win_states["TNFR1"]["binder"].sequence), model_pass.calls[0][1])
        self.assertEqual(set(win_preds), {"TNFR1", "p75NTR"})

    def test_non_merged_backward_compatibility(self):
        states, t_tnfr1, t_p75 = self._build_states()
        ds = _make_design_settings(
            _two_targets(),
            {
                "screen_steps": 4,
                "refine_steps": 2,
                "anneal_steps": 2,
                "harden_steps": 2,
                "multitarget_merged_gradients": False,
                "multitarget_swap_patience": 2,
                "multitarget_swap_threshold": 0.5,
            },
        )
        losses = {
            "l_tnfr1": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.0, frozenset({"TNFR1"})),
            "l_p75": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.5, frozenset({"p75NTR"})),
        }
        g_tnfr1 = jnp.ones((8, 20), dtype=jnp.float32) * 0.1
        g_p75 = jnp.ones((8, 20), dtype=jnp.float32) * 0.15
        # Low iptm (0.2 < 0.5) forces patience-based rotation: 2 steps TNFR1 then 2 steps p75NTR (1 call/update).
        model = _RecordingDiffModel({"TNFR1": g_tnfr1, "p75NTR": g_p75}, iptm_fn=lambda name, idx, seq: 0.2)
        sched = build_target_schedule(ds, states, iterations=4, design_stage="screen")
        self.assertFalse(sched.merged_target_gradients)
        self.assertIs(sched.target_transition, OBJECTIVE_GATED)
        opt = LogitSequenceOptimizer(iterations=4)
        run_gradient_design_stage(states, model, losses, opt, sched, select_best_round=False)
        self.assertEqual([name for name, _ in model.calls], ["TNFR1", "TNFR1", "p75NTR", "p75NTR"])
        self.assertEqual(opt.sequence_update_count, 4)

    def test_mixed_design_schedule_records_merged_predictions_before_switch(self):
        states, t_tnfr1, t_p75 = self._build_states()
        g_tnfr1 = jnp.ones((8, 20), dtype=jnp.float32) * 0.2
        g_p75 = jnp.ones((8, 20), dtype=jnp.float32) * 0.3
        model = _RecordingDiffModel({"TNFR1": g_tnfr1, "p75NTR": g_p75})

        mt_sched = MultitargetSchedule(
            {"TNFR1": t_tnfr1, "p75NTR": t_p75},
            {"TNFR1": "target", "p75NTR": "target"},
            iterations=1,
            merged_target_gradients=True,
        )
        # Second schedule completes immediately after 0 remaining updates so MixedDesignSchedule switches on update 1.
        second_sched = FixedTargetSchedule(iterations=0)
        mixed = MixedDesignSchedule([mt_sched, second_sched], iterations_per_schedule=[1, 1])
        opt = LogitSequenceOptimizer(iterations=1)
        losses = {
            "l_tnfr1": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.0, frozenset({"TNFR1"})),
            "l_p75": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.5, frozenset({"p75NTR"})),
        }
        recorded = []
        run_gradient_design_stage(
            states,
            model,
            losses,
            opt,
            mixed,
            record_sequence_update=lambda step, preds: recorded.append((step, set(preds))),
            select_best_round=False,
        )
        self.assertEqual(recorded, [(1, {"TNFR1", "p75NTR"})])

    def test_full_stage_progression_screen_refine_anneal_harden(self):
        states, t_tnfr1, t_p75 = self._build_states()
        ds = _make_design_settings(
            _two_targets(),
            {"screen_steps": 2, "refine_steps": 2, "anneal_steps": 2, "harden_steps": 2},
        )
        losses = {
            "l_tnfr1": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.0, frozenset({"TNFR1"})),
            "l_p75": DesignLoss(lambda s, p: jnp.asarray(0.5), 1.5, frozenset({"p75NTR"})),
        }
        g_tnfr1 = jnp.ones((8, 20), dtype=jnp.float32) * 0.1
        g_p75 = jnp.ones((8, 20), dtype=jnp.float32) * 0.15
        model = _RecordingDiffModel({"TNFR1": g_tnfr1, "p75NTR": g_p75}, iptm_fn=lambda name, idx, seq: 0.6)

        stage_plan = build_stage_plan(ds, losses, (), model, states)
        target_schedule = build_target_schedule(ds, states, stage_plan[0].sequence_optimizer.iterations, stage_plan[0].name)
        self.assertIsInstance(stage_plan[0].sequence_optimizer, LogitSequenceOptimizer)
        self.assertIsInstance(stage_plan[1].sequence_optimizer, LogitSequenceOptimizer)
        self.assertIsInstance(stage_plan[2].sequence_optimizer, SequenceAnnealingOptimizer)
        self.assertIsInstance(stage_plan[3].sequence_optimizer, OneHotSequenceOptimizer)

        cur_states = states
        stage_calls: dict[str, list[str]] = {}
        for stage in stage_plan:
            before = len(model.calls)
            sched = build_design_schedule(
                ds,
                states,
                losses,
                stage.sequence_optimizer.iterations,
                jax.random.PRNGKey(0),
                target_schedule,
                stage.name,
            )
            cur_states, _ = run_gradient_design_stage(
                cur_states,
                model,
                losses,
                stage.sequence_optimizer,
                sched,
                select_best_round=False,
            )
            stage_calls[stage.name] = [name for name, _ in model.calls[before:]]

        # screen, refine, anneal: 2 merged updates each -> 4 calls starting on TNFR1 every stage.
        self.assertEqual(stage_calls["screen"], ["TNFR1", "p75NTR", "TNFR1", "p75NTR"])
        self.assertEqual(stage_calls["refine"], ["TNFR1", "p75NTR", "TNFR1", "p75NTR"])
        self.assertEqual(stage_calls["anneal"], ["TNFR1", "p75NTR", "TNFR1", "p75NTR"])
        # harden: non-merged by default -> 2 single-target calls starting on TNFR1, then rotating to p75NTR (iptm=0.6 > 0.5).
        self.assertEqual(stage_calls["harden"], ["TNFR1", "p75NTR"])


if __name__ == "__main__":
    unittest.main()
