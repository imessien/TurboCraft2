# Portions Copyright (c) 2026 Martin Pacesa, University of Zurich, and the BindCraft2 contributors (see LICENSES/BindCraft2-SAL.txt).
# Modifications and additions Copyright (c) 2026 Ariax Bio, LLC (see LICENSE).
# SPDX-License-Identifier: LicenseRef-BindCraft2-SAL AND LicenseRef-AriaxBio-SAL-1.0
import concurrent.futures
import contextvars
import os
import threading
import time
from dataclasses import dataclass
import jax
from bindcraft import _apple
from bindcraft.af2 import AlphaFoldDesignModel, MONOMER_POOL, MULTIMER_POOL, campaign_length_bucket, pad_design_chains, padded_prediction_complex, padded_prediction_length
from bindcraft.campaign_output import trajectory_output_path, CampaignProgress, DEFAULT_PROJECT_FOLDER, RANKING_METRIC, RANK_STAGE, REFOLD_STAGE, TRAJECTORY_STAGE, accepted_state_suffixes, append_accepted_design, append_campaign_metrics, archive_trajectory_folder, claimed_trajectory_directory, designed_span_stamp, discard_trajectory_structures, drawn_weight_stamp, model_score_stamp, rank_accepted_designs, reprediction_facts, structure_metadata, stage_folder, stage_table, target_ordered_row, timing_stamp, weighted_target_order, write_campaign_metadata, write_campaign_summary
from bindcraft.campaign_log import binder_optimization, campaign_budget_exhausted, campaign_closed, campaign_header, campaign_label, design_worker_index, speaks_for_the_campaign, trajectory_already_designed, trajectory_design_label, trajectory_header
from bindcraft.design_identity import design_hash, design_name
from bindcraft.parameter_sweep import arm_trajectory_budget, autotuned_settings, autotuned_stamp, parameter_sweep_arms, parameter_sweep_options, sweep_block_budgets, write_sweep_record
from bindcraft.MPNN_stage import redesign_and_validate_binders
from bindcraft.filters import INTERFACE_PDAE_METRICS, _filter_pass_cache, all_atom_clashes_metric, backbone_clashes_metric, binder_chain_sequences, design_sequence_report, design_stage_filters, evaluate_design_filters, residue_confidence_tracks, validates_unbound_binder
from bindcraft.design_workers import dispatch_design_workers, running_as_design_worker
from bindcraft.desperation import desperate_settings
from bindcraft.ligandmpnn import LigandMPNNSequenceModel
from bindcraft.loss import DISTOGRAM_DEPENDENT_LOSSES
from bindcraft.model_weights import is_ligandmpnn_variant, model_weights, resolve_ligandmpnn_model_name
from bindcraft.preflight import cleaned_campaign_settings, preflight_campaign
from bindcraft.protein import BINDER_ALONE, StructurePrediction, relax_protein_complex, superposed_on_binder, write_structure
from bindcraft.proteinmpnn import ProteinMPNNSequenceModel
from bindcraft.settings import DEFAULT_SETTINGS, PRESET_TIERS, build_design_settings, design_seeds_from_given_coordinates, parse_setting_overrides, read_campaign_metadata, read_settings, requested_core_profiles, requested_preset_names, resolve_cyclic_offset_mode, resolve_fast_kernels, resolve_validation_crop_flank, resolve_validation_model, select_design_and_validation_models, target_state_names, validation_seeds_from_given_coordinates
from bindcraft.protein_preparation import crops_a_disordered_target, receptor_chain_layouts, design_residue_count, frame_holding_target, initialize_design_trajectory, prepare_targets, states_holding_the_frame, target_frame_report, sampled_trajectory_values, validation_target_states
from bindcraft.target_schedule import losses_for_active_states
from bindcraft.trajectory import primary_target_state, run_trajectory
from bindcraft.trajectory_output import copy_trajectory_animation

DEFAULT_TRAJECTORY_ONLY_BUDGET = 100

def campaign_trajectory_budget(settings: dict) -> int | None:
    max_trajectories = settings.get('max_trajectories') or (DEFAULT_TRAJECTORY_ONLY_BUDGET if settings.get('trajectory_only') else None)
    arms = parameter_sweep_arms(settings)
    return arm_trajectory_budget(max_trajectories, len(arms)) if arms else max_trajectories

def scored_trajectory_metrics(design_settings, protein_states, predictions) -> dict[str, float]:
    #score the hallucinated pose on the same battery the refold stage runs, so the trajectory table is comparable rather than a dump of the optimiser's own loss terms
    if not predictions:
        return {}
    binder_chain = design_settings.designed_binder_chain
    target_prefix = design_settings.target_chain_prefix
    primary = next((name for name in target_state_names(design_settings) if name in predictions), primary_target_state(protein_states))
    stage_filters = design_stage_filters(design_settings, protein_states, 'final', campaign_filters=design_settings.filters)
    _result, metrics = evaluate_design_filters(stage_filters, protein_states, predictions)
    for name, interface_pdae in INTERFACE_PDAE_METRICS.items():
        value = interface_pdae(protein_states, predictions, prediction_state=primary, binder=binder_chain, target=f'{target_prefix}_{primary}')
        if value is not None:
            metrics[name] = value
    metrics['Binder_Sequence'] = binder_chain_sequences(predictions[primary].protein_complex, binder_chain)
    return metrics

def settings_provenance(settings: dict, setting_overrides: tuple[str, ...] | list[str]=()) -> dict[str, str]:
    #which preset file each tier drew from, and any overrides passed on top, recorded on every row of every table
    tiers = {'settings_core': requested_core_profiles(settings) or ('default',)}
    for tier in PRESET_TIERS:
        tiers[f'settings_{tier}'] = requested_preset_names(settings, tier)
    provenance = {name: ';'.join(names) for name, names in tiers.items() if names}
    if setting_overrides:
        provenance['settings_overrides'] = ' '.join(str(override) for override in setting_overrides)
    return provenance

def binder_protomer_length(protein_complex: dict, binder: str) -> int:
    return len(binder_chain_sequences(protein_complex, binder).split('/')[0])

def refuse_predictor_without_distogram(settings: dict, design_model) -> None:
    if getattr(design_model, 'provides_distogram', True):
        return
    needed = sorted(name for name in (settings.get('losses') or {}) if name.split('.')[0] in DISTOGRAM_DEPENDENT_LOSSES)
    if needed:
        raise ValueError(f"{type(design_model).__name__} returns no distogram, and these losses read one: {', '.join(needed)}. Use a predictor that provides a distogram, or drop those losses.")

def apply_desperation_settings(design_model, validation_model, settings: dict) -> None:
    design_model.num_recycle = int(settings.get('design_recycles', DEFAULT_SETTINGS['design_recycles']))
    for prediction_model in (design_model, validation_model):
        if prediction_model is not None:
            prediction_model.target_flexibility = float(settings.get('target_flexibility', DEFAULT_SETTINGS['target_flexibility']))
    if design_model is not None:
        design_model.large_complex_initialization = design_seeds_from_given_coordinates(settings)
    if validation_model is not None:
        validation_model.large_complex_initialization = validation_seeds_from_given_coordinates(settings)

def desperate_prediction_pools(design_model, validation_model, settings: dict, build_validation_model) -> tuple:
    selected_models = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)
    design_model.models = tuple(model for model in selected_models.design_models if model in design_model.model_families) or design_model.models
    if validation_model is None or all(model in validation_model.model_families for model in selected_models.validation_models):
        return validation_model, selected_models.validation_models
    print(f"desperation: validation moves to the {resolve_validation_model(settings)} pool {selected_models.validation_models}, held out of the {len(design_model.models)} models design was narrowed to {design_model.models}", flush=True)
    return build_validation_model(selected_models.validation_models), selected_models.validation_models

def relaxed_accepted_design(validated_binder, primary_target: str, design_name: str, settings: dict) -> dict | None:
    try:
        relaxed_complex = relax_protein_complex(validated_binder.predictions[primary_target].protein_complex, {name[len('relax_'):]: value for name, value in settings.items() if name.startswith('relax_') and name != 'relax_accepted_designs'})
    except Exception as relax_failure:
        print(f'{design_name}: relaxation failed, keeping only the design as predicted ({relax_failure})', flush=True)
        return None
    relaxed_predictions = {primary_target: StructurePrediction(protein_complex=relaxed_complex, metrics=validated_binder.predictions[primary_target].metrics)}
    for check, clash_metric in (('Backbone_Clashes', backbone_clashes_metric), ('All_Atom_Clashes', all_atom_clashes_metric)):
        if check in validated_binder.metrics:
            validated_binder.metrics[f'Relaxed_{check}'] = clash_metric({}, relaxed_predictions, prediction_state=primary_target)
    validated_binder.metrics['Relaxed'] = 1.0
    return relaxed_complex

def _padded_state_shape_key(protein_states: dict) -> tuple:
    """Canonical gradient compile signature matching complex-aligned pad_design_chains shapes."""
    return tuple(
        (state_name, tuple((chain_name, len(protein)) for chain_name, protein in sorted(protein_complex.items())))
        for state_name, protein_complex in sorted(protein_states.items())
    )

def _grad_length_bucket_key(
    drawn_binder_length: int,
    trajectory_targets: dict,
    bucket_size: int,
    target_pad_length: int = 0,
    binder_copies: int = 1,
) -> tuple:
    """Complex-aligned gradient bucket key matching pad_design_chains for variable-length campaigns."""
    target_lens = tuple(
        (name, max(len(p), target_pad_length) if target_pad_length else len(p))
        for name, p in sorted(trajectory_targets.items())
    )
    if bucket_size <= 1:
        return (int(drawn_binder_length), int(binder_copies), target_lens)
    if binder_copies <= 1 and len(target_lens) == 1:
        t_name, t_len = target_lens[0]
        aligned_total = padded_prediction_length(int(drawn_binder_length) + t_len, bucket_size)
        return ((t_name, t_len, aligned_total),)
    binder_bucket = padded_prediction_length(int(drawn_binder_length), bucket_size)
    return (
        binder_bucket,
        int(binder_copies),
        tuple((t_name, t_len, padded_prediction_length(binder_bucket + t_len, bucket_size)) for t_name, t_len in target_lens),
    )

def trajectory_length_bucket(design_settings, key: jax.Array, trajectory_number: int, target_pad_length: int = 0) -> tuple:
    drawn, targets = sampled_trajectory_values(design_settings, jax.random.fold_in(key, trajectory_number))
    return _grad_length_bucket_key(
        int(drawn['binder_length']),
        targets,
        campaign_length_bucket(design_settings.settings),
        target_pad_length=target_pad_length,
        binder_copies=max(1, int(getattr(design_settings.binder, 'copies', 1))),
    )

def resolved_attention_route(design_settings, alphafold_model, key: jax.Array) -> str:
    # Keep design_hash's attention_backend canonical across fast_kernels=true|false so
    # --core benchmark A/B runs and resume: true pair 1:1. Actual runtime kernel/fallback
    # state is recorded in campaign_metadata.json.
    return alphafold_model.attention_backend

def _bg_compile_forced() -> bool:
    return os.environ.get('BC2_BG_COMPILE', '').strip().lower() == 'force'


def _mpnn_warmup_signature(decode_states: dict, bucket_size: int, target_pad_length: int, tied: bool, seq_candidates: int) -> tuple:
    """Exact ProteinMPNN compile signature: padded chain lengths per state, tie mode, and candidate batch counts."""
    if tied:
        state_names = tuple(sorted(decode_states))
        separated = {
            f'{chain_name}.{state_name}': protein
            for state_name in state_names
            for chain_name, protein in decode_states[state_name].items()
        }
        padded = padded_prediction_complex(separated, bucket_size, target_pad_length)
        chain_lens = tuple(len(padded[name]) for name in sorted(padded))
        return ('tied', seq_candidates, chain_lens)
    rotation = tuple(decode_states)
    assigned = [rotation[i % len(rotation)] for i in range(seq_candidates)]
    per_state = []
    for state_name in sorted(decode_states):
        cnt = assigned.count(state_name)
        if cnt > 0:
            padded = padded_prediction_complex(decode_states[state_name], bucket_size, target_pad_length)
            per_state.append((state_name, cnt, tuple(len(padded[name]) for name in sorted(padded))))
    return ('untied', tuple(per_state))


def _model_compile_config(model) -> tuple:
    lock = getattr(model, '_state_lock', None)
    if lock is not None:
        with lock:
            return (model.num_recycle, model.target_flexibility, model.large_complex_initialization)
    return (getattr(model, 'num_recycle', 0), getattr(model, 'target_flexibility', 0.0), getattr(model, 'large_complex_initialization', False))


def _predict_state_lengths(protein_states: dict, bucket_size: int, target_pad_length: int) -> tuple[int, ...]:
    lengths = []
    for state_name in sorted(protein_states):
        comp = protein_states[state_name]
        if target_pad_length:
            comp = padded_prediction_complex(comp, bucket_size, target_pad_length)
        lengths.append(padded_prediction_length(sum(len(p) for p in comp.values()), bucket_size))
    return tuple(lengths)


def _single_state_gradient_slices(protein_states: dict, losses: dict) -> list[tuple[dict, dict]]:
    """Match MultitargetSchedule's single-active-state gradient calls when len(states) > 1."""
    if len(protein_states) <= 1:
        return [(protein_states, losses)]
    slices = []
    for state_name in sorted(protein_states):
        if state_name == BINDER_ALONE:
            continue
        active = {state_name: protein_states[state_name]}
        slices.append((active, losses_for_active_states(losses, active)))
    return slices or [(protein_states, losses)]


def _background_compile_allowed(max_state_residues: int = 0) -> bool:
    if _apple.is_metal_backend():
        return False
    if os.environ.get('BC2_BG_COMPILE', '1').strip().lower() in ('0', 'false', 'f', 'no', 'n', 'off'):
        return False
    from bindcraft import _accel_cuda
    if not _accel_cuda.is_cuda_backend():
        return False
    vram_gib = _accel_cuda.effective_cuda_vram_gib()
    if vram_gib > 0.0:
        if vram_gib < 18.0:
            return False
        if max_state_residues > 640 and vram_gib < 40.0:
            return False
    return True


def _validation_warmup_states(design_settings, trajectory_random_key: jax.Array, trajectory_seed: int, targets: dict | None=None) -> dict:
    init_key, _ = jax.random.split(trajectory_random_key)
    protein_states, _multi_chain_binders, _losses = initialize_design_trajectory(design_settings, init_key, targets)
    target_states = {name: comp for name, comp in protein_states.items() if name != BINDER_ALONE}
    val_states = dict(validation_target_states(design_settings, target_states, trajectory_seed))
    needs_unbound = (
        BINDER_ALONE in protein_states
        or validates_unbound_binder(design_settings.filters)
        or any(BINDER_ALONE in group for group in design_settings.binder_shapes)
    )
    if needs_unbound and val_states:
        first_complex = next(iter(val_states.values()))
        binder_only = {c: p for c, p in first_complex.items() if c in design_settings.binder_chains}
        if binder_only:
            val_states[BINDER_ALONE] = binder_only
    return val_states


def _representative_models_by_family(model, model_names: tuple[str, ...]) -> tuple[str, ...]:
    seen: set = set()
    reps: list[str] = []
    for name in model_names:
        family = model.model_families.get(name)
        if family is not None and family not in seen:
            seen.add(family)
            reps.append(name)
    return tuple(reps)


def compile_next_length_bucket(design_settings, alphafold_model, key: jax.Array, trajectory_number: int) -> threading.Thread:
    ctx = contextvars.copy_context()
    from bindcraft.af import accel
    fast_override = accel._FAST_KERNELS_CTX.get()
    def compile_gradient_graph() -> None:
        def _run() -> None:
            protein_states, _multi_chain_binders, losses = initialize_design_trajectory(design_settings, jax.random.split(jax.random.fold_in(key, trajectory_number))[0])
            for active_states, active_losses in _single_state_gradient_slices(protein_states, losses):
                alphafold_model.sequence_gradients(active_states, active_losses, model=alphafold_model.models[0], compile_only=True, compile_blocking=False)
            alphafold_model.predict(protein_states, model=alphafold_model.models[0], compile_only=True, compile_blocking=False)
        try:
            def _in_ctx() -> None:
                if fast_override is not None:
                    with accel.fast_kernels_context(fast_override):
                        _run()
                else:
                    _run()
            ctx.run(_in_ctx)
        except Exception as compile_failure:
            print(f'compiling the next length bucket failed, leaving it to the trajectory that folds there ({compile_failure})', flush=True)
    compile_thread = threading.Thread(target=compile_gradient_graph, daemon=True)
    compile_thread.start()
    return compile_thread


class _CampaignBackgroundCompiler:
    """Single-worker background XLA precompiler serialized strictly after foreground compiles.

    Prevents T1 foreground-vs-background compile contention on variable-length campaigns and
    overlaps design-predict (mutate) + held-out validation compilation with steady-state GPU
    gradient steps.
    """

    def __init__(self) -> None:
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='tc2_bg_compile')
        self._lock = threading.Lock()
        self._queued: set[tuple] = set()
        self._closed = False

    def submit_once(self, task_key: tuple, fn) -> None:
        with self._lock:
            if self._closed or task_key in self._queued:
                return
            self._queued.add(task_key)
        ctx = contextvars.copy_context()
        from bindcraft.af import accel
        fast_override = accel._FAST_KERNELS_CTX.get()
        def _wrapped() -> None:
            completed = False
            try:
                def _run():
                    if fast_override is not None:
                        with accel.fast_kernels_context(fast_override):
                            return fn()
                    return fn()
                result = ctx.run(_run)
                completed = (result is not False)
            except Exception as compile_failure:
                print(f'background compile ({task_key[0]}) skipped, leaving it to execution ({compile_failure})', flush=True)
            finally:
                if not completed:
                    with self._lock:
                        self._queued.discard(task_key)
        try:
            self._executor.submit(_wrapped)
        except RuntimeError:
            with self._lock:
                self._queued.discard(task_key)

    def close(self, wait: bool=True) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=True)


def _make_bg_scheduler(
    *,
    bg_compiler: _CampaignBackgroundCompiler,
    alphafold_model,
    validation_model,
    validation_models: tuple[str, ...],
    design_settings,
    key: jax.Array,
    trajectory_random_key: jax.Array,
    trajectory_seed: int,
    trajectory_targets: dict,
    drawn_binder_length: int,
    trajectory_length: int,
    next_length_bucket: object | None,
    next_trajectory_number: int,
    design_reps: tuple[str, ...],
    design_cfg: tuple,
    val_cfg: tuple | None,
    compiled_length_buckets: set,
    compiled_buckets_lock: threading.Lock,
):
    """Build a snapshot-bound background compile scheduler with zero loop-variable capture."""
    bucket_size = getattr(alphafold_model, 'length_bucket_size', 32)
    target_pad_len = getattr(alphafold_model, 'target_pad_length', 0)
    # Exact padded predict complex length key (handles binder-bucket vs complex-bucket splits!)
    if target_pad_len:
        predict_complex_lens = tuple(
            padded_prediction_length(trajectory_length + target_pad_len, bucket_size)
            for _ in sorted(trajectory_targets)
        )
    else:
        predict_complex_lens = tuple(
            padded_prediction_length(drawn_binder_length + len(p), bucket_size)
            for _, p in sorted(trajectory_targets.items())
        )
    needs_unbound_val = (
        validates_unbound_binder(design_settings.filters)
        or any(BINDER_ALONE in group for group in design_settings.binder_shapes)
    )
    has_val_crop_flank = crops_a_disordered_target(design_settings) and bool(resolve_validation_crop_flank(design_settings.settings))
    # drawn_binder_length is already summed across all binder chains.
    unbound_val_len = padded_prediction_length(drawn_binder_length, bucket_size)
    val_predict_lens = predict_complex_lens + ((unbound_val_len,) if needs_unbound_val else ())
    force_bg = _bg_compile_forced()

    def _schedule() -> None:
        max_res = trajectory_length + max((len(p) for p in trajectory_targets.values()), default=0)
        if not _background_compile_allowed(max_res):
            return
        # Priority 1: design model's forward predict (used by mutate at end of current trajectory).
        # Skip only when already loaded in-process RAM; if only on persistent disk cache, preload
        # in the background during T1's gradient steps so mutate never stalls foreground tracing/deserialization.
        for d_rep in design_reps:
            d_fam = alphafold_model.model_families[d_rep]
            d_skip_key = ('design_predict', predict_complex_lens, d_fam, design_cfg)
            if (
                not force_bg
                and hasattr(alphafold_model, 'has_in_memory_prediction_shape')
                and all(
                    alphafold_model.has_in_memory_prediction_shape(
                        d_rep, clen, num_recycle=design_cfg[0], target_flexibility=design_cfg[1], large_complex_initialization=design_cfg[2]
                    )
                    for clen in predict_complex_lens
                )
            ):
                continue
            def _compile_design_predict(rep_name=d_rep) -> bool:
                p_states, _mcb, _ls = initialize_design_trajectory(design_settings, jax.random.split(trajectory_random_key)[0], trajectory_targets)
                alphafold_model.predict(p_states, model=rep_name, compile_only=True, compile_blocking=False)
                return bool(getattr(getattr(alphafold_model, '_tls', None), 'predict_compile_ready', True))
            bg_compiler.submit_once(d_skip_key, _compile_design_predict)

        # Priority 2: held-out validation model (complex + unbound monomer) needed right after mutate.
        if validation_model is not None and validation_models:
            val_reps = _representative_models_by_family(validation_model, validation_models)
            for val_rep in val_reps:
                val_fam = validation_model.model_families[val_rep]
                v_skip_key = ('val_predict', predict_complex_lens, trajectory_length, val_fam, val_cfg)
                if (
                    not force_bg
                    and not has_val_crop_flank
                    and val_cfg is not None
                    and hasattr(validation_model, 'has_in_memory_prediction_shape')
                    and all(
                        validation_model.has_in_memory_prediction_shape(
                            val_rep, vlen, num_recycle=val_cfg[0], target_flexibility=val_cfg[1], large_complex_initialization=val_cfg[2]
                        )
                        for vlen in val_predict_lens
                    )
                ):
                    continue
                def _compile_val(rep_name=val_rep) -> bool:
                    v_states = _validation_warmup_states(design_settings, trajectory_random_key, trajectory_seed, targets=trajectory_targets)
                    validation_model.predict(v_states, model=rep_name, compile_only=True, compile_blocking=False)
                    return bool(getattr(getattr(validation_model, '_tls', None), 'predict_compile_ready', True))
                bg_compiler.submit_once(v_skip_key, _compile_val)

        # Priority 3: next trajectory's length bucket lookahead (only if distinct and not yet compiled)
        if next_length_bucket is not None:
            with compiled_buckets_lock:
                already = next_length_bucket in compiled_length_buckets
            if not already:
                def _compile_next() -> bool:
                    n_states, _mcb, n_losses = initialize_design_trajectory(design_settings, jax.random.split(jax.random.fold_in(key, next_trajectory_number))[0])
                    grad_slices = _single_state_gradient_slices(n_states, n_losses)
                    all_ready = True
                    for d_rep in design_reps:
                        for active_states, active_losses in grad_slices:
                            alphafold_model.sequence_gradients(active_states, active_losses, model=d_rep, compile_only=True, compile_blocking=False)
                            if not getattr(getattr(alphafold_model, '_tls', None), 'grad_compile_ready', True):
                                all_ready = False
                    if all_ready:
                        with compiled_buckets_lock:
                            compiled_length_buckets.add(next_length_bucket)
                    for d_rep in design_reps:
                        alphafold_model.predict(n_states, model=d_rep, compile_only=True, compile_blocking=False)
                    return all_ready
                bg_compiler.submit_once(('next_bucket', next_length_bucket, design_cfg), _compile_next)

    return _schedule

def write_trajectory_design(design_settings, protein_states, predictions, trajectory_directory: str, receptor_chains: dict) -> None:
    """The fold the hallucination stage ended on, before ProteinMPNN redraws its sequence and before the monomer checks.

    save_design_frames keeps every sequence update, which is thousands of files nobody reads; this keeps
    the one structure the gradient actually built, so what redesign made of the binder can be read
    against what was handed to it. A multitarget trajectory writes the pose it reached on each target,
    and an induced-fit or fold-switching one writes the unbound fold beside them, since the pair is the
    switch."""
    primary_target = next((name for name in target_state_names(design_settings) if name in predictions), primary_target_state(protein_states))
    primary_complex = predictions[primary_target].protein_complex
    framed_states = states_holding_the_frame({name: state_complex for name, state_complex in protein_states.items() if name != BINDER_ALONE}, frame_holding_target(design_settings), design_settings.target_chain_prefix)
    state_suffixes = accepted_state_suffixes(design_settings.prepared_states, predictions)
    for state, prediction in predictions.items():
        suffix = '_monomer' if state == BINDER_ALONE else state_suffixes.get(state, '')
        #every state but the one holding the target frame is read against the binder it shares
        on_its_own_frame = state == primary_target or state in framed_states
        written_complex = prediction.protein_complex if on_its_own_frame else superposed_on_binder(prediction.protein_complex, primary_complex)
        write_structure(written_complex, trajectory_output_path(trajectory_directory, f'trajectory{suffix}.cif'), plddt=prediction.metrics.get('plddt'),
                        metadata=structure_metadata(campaign_label(design_settings.settings), prediction.metrics, design_settings, state=state, stage='trajectory'),
                        residue_metrics=residue_confidence_tracks(predictions, state), receptor_chains=receptor_chains)

def run_campaign_arm(settings: dict, project_folder: str, alphafold_model, validation_model, mpnn_model, key: jax.Array, max_trajectories: int | None, build_validation_model, autotune: bool=True, closing: bool=True, metadata: dict[str, str] | None=None) -> int:
    requested_designs = int(settings.get('number_of_final_designs', 1))
    design_settings = build_design_settings(settings)
    target_chain_prefix = design_settings.target_chain_prefix
    receptor_chains = receptor_chain_layouts(design_settings)
    trajectories_dir = stage_folder(project_folder, TRAJECTORY_STAGE)
    accepted_dir = stage_folder(project_folder, RANK_STAGE)
    relaxed_dir = os.path.join(accepted_dir, 'relaxed')
    trajectories_csv = stage_table(project_folder, TRAJECTORY_STAGE)
    candidates_csv = stage_table(project_folder, REFOLD_STAGE)
    campaign_progress = CampaignProgress(project_folder, requested_designs, max_trajectories)
    compiled_length_buckets: set = set()
    compiled_buckets_lock = threading.Lock()
    compiling_next_length: threading.Thread | None = None
    fast_kernels_on = bool(getattr(alphafold_model, 'fast_kernels', False))
    bg_compiler = _CampaignBackgroundCompiler() if (fast_kernels_on and not _apple.is_metal_backend()) else None
    worker_label = f" | worker {os.environ['BINDCRAFT_WORKER_ID']}" if 'BINDCRAFT_WORKER_ID' in os.environ else ''
    if speaks_for_the_campaign() and len(design_settings.prepared_states) > 1:
        print(target_frame_report(prepare_targets(design_settings), frame_holding_target(design_settings)), flush=True)
    if mpnn_model is None and speaks_for_the_campaign():
        print(f'trajectory-only: no ProteinMPNN redesign, no design will be accepted; stopping at max_trajectories={max_trajectories}', flush=True)
    try:
        while True:
            claimed = campaign_progress.claim_trajectory()
            if claimed is None:
                break
            trajectory_number, accepted_design_count = claimed
            tuned_settings = autotuned_settings(campaign_progress, settings, project_folder) if autotune else settings
            tuned_settings, desperation = desperate_settings(tuned_settings, project_folder)
            if desperation:
                print(desperation, flush=True)
            design_settings = build_design_settings(tuned_settings) if tuned_settings != design_settings.settings else design_settings
            trajectory_random_key = jax.random.fold_in(key, trajectory_number)
            validation_model, validation_models = desperate_prediction_pools(alphafold_model, validation_model, tuned_settings, build_validation_model)
            for prediction_model in (alphafold_model, validation_model, mpnn_model):
                if prediction_model is not None:
                    prediction_model.key = trajectory_random_key
            apply_desperation_settings(alphafold_model, validation_model, tuned_settings)
            autotuned = autotuned_stamp(settings, tuned_settings)
            drawn, trajectory_targets = sampled_trajectory_values(design_settings, trajectory_random_key)
            attention_route = resolved_attention_route(design_settings, alphafold_model, trajectory_random_key)
            identity, _hashed_values = design_hash(tuned_settings, {**drawn, 'design_models': list(alphafold_model.models), 'attention_backend': attention_route}, trajectory_targets)
            name = design_name(trajectory_design_label(settings, tuple(state.objective for state in design_settings.prepared_states)), drawn['binder_length'], identity, settings.get('hash_design_names', True), trajectory_number)
            print(trajectory_header(trajectory_number, name, accepted_design_count, requested_designs, worker_label, autotuned), flush=True)
            trajectory_directory = os.path.join(trajectories_dir, name)
            if not claimed_trajectory_directory(trajectory_directory):
                print(trajectory_already_designed(name), flush=True)
                continue
            bucket_size = campaign_length_bucket(settings)
            target_pad_len = getattr(alphafold_model, 'target_pad_length', 0)
            trajectory_length = padded_prediction_length(drawn['binder_length'], bucket_size)
            grad_bucket_key = _grad_length_bucket_key(
                int(drawn['binder_length']),
                trajectory_targets,
                bucket_size,
                target_pad_length=target_pad_len,
                binder_copies=max(1, int(getattr(design_settings.binder, 'copies', 1))),
            )
            with compiled_buckets_lock:
                compiled_fresh = grad_bucket_key not in compiled_length_buckets
                compiled_length_buckets.add(grad_bucket_key)
            has_multiple_lengths = bool(design_settings.binder.scaffold) or len(set(design_settings.binder.lengths)) > 1
            more_trajectories_expected = max_trajectories is None or trajectory_number < max_trajectories
            allow_lookahead = (
                tuned_settings.get('compile_next_length', True)
                and not _apple.is_metal_backend()
                and design_worker_index() is None
                and has_multiple_lengths
                and more_trajectories_expected
            )
            next_length_bucket = trajectory_length_bucket(design_settings, key, trajectory_number + 1, target_pad_length=target_pad_len) if allow_lookahead else None
            if bg_compiler is not None:
                schedule_bg = _make_bg_scheduler(
                    bg_compiler=bg_compiler,
                    alphafold_model=alphafold_model,
                    validation_model=validation_model,
                    validation_models=tuple(validation_models),
                    design_settings=design_settings,
                    key=key,
                    trajectory_random_key=trajectory_random_key,
                    trajectory_seed=drawn['trajectory_seed'],
                    trajectory_targets=trajectory_targets,
                    drawn_binder_length=int(drawn['binder_length']),
                    trajectory_length=trajectory_length,
                    next_length_bucket=next_length_bucket,
                    next_trajectory_number=trajectory_number + 1,
                    design_reps=_representative_models_by_family(alphafold_model, tuple(alphafold_model.models)),
                    design_cfg=_model_compile_config(alphafold_model),
                    val_cfg=_model_compile_config(validation_model) if validation_model is not None else None,
                    compiled_length_buckets=compiled_length_buckets,
                    compiled_buckets_lock=compiled_buckets_lock,
                )
                if compiled_fresh and hasattr(alphafold_model, 'set_post_first_gradient_hook'):
                    # Defer background compiles until T1's foreground compile & step 1 complete (zero GIL/XLA contention!)
                    alphafold_model.set_post_first_gradient_hook(schedule_bg)
                else:
                    schedule_bg()
            elif next_length_bucket is not None and next_length_bucket not in compiled_length_buckets and (compiling_next_length is None or not compiling_next_length.is_alive()):
                compiling_next_length = compile_next_length_bucket(design_settings, alphafold_model, key, trajectory_number + 1)
                compiled_length_buckets.add(next_length_bucket)
            design_started = time.time()
            try:
                protein_states, predictions, failed_stage = run_trajectory(design_settings, alphafold_model, trajectory_random_key, trajectory_directory=trajectory_directory, targets=trajectory_targets)
            finally:
                if hasattr(alphafold_model, 'set_post_first_gradient_hook'):
                    alphafold_model.set_post_first_gradient_hook(None)
            target_order = weighted_target_order(design_settings.prepared_states)
            metrics = scored_trajectory_metrics(design_settings, protein_states, predictions) if failed_stage is None else {}
            if settings.get('save_design_trajectory') and predictions:
                write_trajectory_design(design_settings, protein_states, predictions, trajectory_directory, receptor_chains)
            append_campaign_metrics(trajectories_csv, target_ordered_row({'design': name, 'trajectory': trajectory_number, 'length': drawn['binder_length'], 'hash': identity, 'terminated': failed_stage or '', 'autotuned': autotuned, **drawn_weight_stamp(drawn), **metrics, 'Timing': timing_stamp(worker=os.environ.get('BINDCRAFT_WORKER_ID', '0'), start=design_started, design=time.time() - design_started, compiled=int(compiled_fresh)), **(metadata or {})}, target_order))
            campaign_progress.record_trajectory_outcome(failed_stage)
            accepted_from_trajectory = 0
            if failed_stage is None and mpnn_model is not None:
                if _apple.is_metal_backend():
                    from bindcraft import _accel_metal
                    _accel_metal.clear_metal_cache()
                print(binder_optimization(settings.get('sequence_candidates', DEFAULT_SETTINGS['sequence_candidates'])), flush=True)
                primary_target = next((name for name in target_state_names(design_settings) if name in predictions), primary_target_state(protein_states))
                binder_chains = design_settings.binder_chains
                binder_chain = design_settings.designed_binder_chain
                binder_alone_complex = predictions[BINDER_ALONE].protein_complex if BINDER_ALONE in predictions else None
                framed_states = states_holding_the_frame({name: complex for name, complex in protein_states.items() if name != BINDER_ALONE}, frame_holding_target(design_settings), target_chain_prefix)
                validated_binders = redesign_and_validate_binders(predictions[primary_target].protein_complex, validation_model, mpnn_model, design_settings, validation_models, binder=binder_chain, target=f'{target_chain_prefix}_{primary_target}', prediction_state=primary_target, target_states=validation_target_states(design_settings, {name: protein_complex for name, protein_complex in protein_states.items() if name != BINDER_ALONE}, drawn['trajectory_seed']), predicted_states={name: prediction.protein_complex for name, prediction in predictions.items() if name != BINDER_ALONE}, multi_chain_binder=binder_chains if design_settings.binder.copies > 1 and design_settings.oligomer_tie == 'symmetric' else (), binder_alone_complex=binder_alone_complex, design_pae=predictions[primary_target].metrics.get('pae'), trajectory_seed=drawn['trajectory_seed'], design=name, design_hash=identity, candidates_csv=candidates_csv, project_folder=project_folder)
                if _apple.is_metal_backend():
                    from bindcraft import _accel_metal
                    _accel_metal.clear_metal_cache()
                for candidate_index, validated_binder in enumerate(validated_binders):
                    accepted_design_count, accepted_from_trajectory = campaign_progress.record_accepted_design(), accepted_from_trajectory + 1
                    candidate_name = f'{name}_seq{candidate_index}'
                    relaxed_complex = relaxed_accepted_design(validated_binder, primary_target, candidate_name, settings) if settings.get('relax_accepted_designs') else None
                    primary_complex = validated_binder.predictions[primary_target].protein_complex
                    candidate_metadata = structure_metadata(campaign_label(settings), {**validated_binder.metrics, **model_score_stamp(validated_binder.model_metrics)}, design_settings, **{**designed_span_stamp(primary_complex, receptor_chains), **(metadata or {}), 'design': candidate_name, 'design_hash': identity, 'validation_models': ' '.join(validation_models), **reprediction_facts(mpnn_model, validation_model), **drawn_weight_stamp(drawn)})
                    state_suffixes = accepted_state_suffixes(design_settings.prepared_states, validated_binder.predictions)
                    write_structure(primary_complex, os.path.join(accepted_dir, f'{candidate_name}{state_suffixes[primary_target]}.cif'), plddt=validated_binder.predictions[primary_target].metrics.get('plddt'), metadata=candidate_metadata, residue_metrics=residue_confidence_tracks(validated_binder.predictions, primary_target, binder_chain, f'{target_chain_prefix}_{primary_target}'), receptor_chains=receptor_chains)
                    #for multitargeting and detargeting
                    for target_state in validated_binder.predictions:
                        if target_state in (primary_target, BINDER_ALONE):
                            continue
                        state_complex = validated_binder.predictions[target_state].protein_complex
                        write_structure(state_complex if target_state in framed_states else superposed_on_binder(state_complex, primary_complex), os.path.join(accepted_dir, f'{candidate_name}{state_suffixes[target_state]}.cif'), plddt=validated_binder.predictions[target_state].metrics.get('plddt'), metadata=candidate_metadata, residue_metrics=residue_confidence_tracks(validated_binder.predictions, target_state, binder_chain, f'{target_chain_prefix}_{target_state}'), receptor_chains=receptor_chains)
                    #conformational switching case
                    if binder_alone_complex is not None and settings.get('save_binder_monomers', True):
                        write_structure(superposed_on_binder(validated_binder.predictions[BINDER_ALONE].protein_complex, primary_complex), os.path.join(accepted_dir, f'{candidate_name}_monomer.cif'), plddt=validated_binder.predictions[BINDER_ALONE].metrics.get('plddt'), metadata=candidate_metadata, residue_metrics=residue_confidence_tracks(validated_binder.predictions, BINDER_ALONE, binder_chain), receptor_chains=receptor_chains)
                    #relaxation case
                    if relaxed_complex is not None:
                        write_structure(relaxed_complex, os.path.join(relaxed_dir, f'{candidate_name}{state_suffixes[primary_target]}.cif'), plddt=validated_binder.predictions[primary_target].metrics.get('plddt'), metadata=candidate_metadata, residue_metrics=residue_confidence_tracks(validated_binder.predictions, primary_target, binder_chain, f'{target_chain_prefix}_{primary_target}'), receptor_chains=receptor_chains)
                    copy_trajectory_animation(trajectory_directory, os.path.join(accepted_dir, f'{candidate_name}.html'))
                    append_accepted_design(project_folder, target_ordered_row({'design': candidate_name, 'length': binder_protomer_length(primary_complex, binder_chain), 'hash': identity, **validated_binder.metrics, **design_sequence_report(validated_binder.predictions, prediction_state=primary_target, binder=binder_chain, target=f'{target_chain_prefix}_{primary_target}', receptor_chains=receptor_chains), **(metadata or {})}, weighted_target_order(design_settings.prepared_states)))
                    if accepted_design_count >= requested_designs:
                        break
            if not accepted_from_trajectory and not settings.get('save_failed_trajectories', True):
                discard_trajectory_structures(trajectory_directory)
            if settings.get('archive_trajectories'):
                archive_trajectory_folder(trajectory_directory)
    finally:
        if bg_compiler is not None:
            bg_compiler.close()
    accepted_design_count, trajectory_count = campaign_progress.campaign_status()
    if closing and design_worker_index() is None and accepted_design_count < requested_designs and max_trajectories and trajectory_count >= max_trajectories:
        print('\n' + campaign_budget_exhausted(max_trajectories, trajectory_count, accepted_design_count, requested_designs), flush=True)
    write_campaign_summary(project_folder)
    rank_accepted_designs(project_folder)
    if design_worker_index() is None and closing:
        print(campaign_closed(accepted_design_count, trajectory_count, RANKING_METRIC), flush=True)
    return trajectory_count

def print_campaign_header(settings: dict, project_folder: str, design_settings) -> None:
    protein_states, _multi_chain_binders, losses = initialize_design_trajectory(design_settings, jax.random.PRNGKey(design_settings.seed))
    chain_residues = {state: {chain: len(protein) for chain, protein in protein_complex.items()} for state, protein_complex in protein_states.items()}
    campaign = campaign_label(settings) or os.path.basename(os.path.normpath(project_folder))
    for line in campaign_header(campaign, settings, chain_residues, {name: loss.weight for name, loss in losses.items()}, tuple(design_settings.prepared_states)):
        print(line, flush=True)

def campaign_redesign_model(settings: dict, design_settings, mpnn_weights: str | None, multi_chain_binders: tuple, length_bucket_size: int, target_pad_length: int):
    if settings.get('trajectory_only'):
        return None
    if is_ligandmpnn_variant(settings.get('mpnn_variant')):
        return LigandMPNNSequenceModel(
            model_name=resolve_ligandmpnn_model_name(settings),
            checkpoint_path=settings.get('ligandmpnn_checkpoint'),
            ligandmpnn_dir=settings.get('ligandmpnn_dir'),
            python_executable=settings.get('ligandmpnn_python'),
            omitted_amino_acids=design_settings.binder.omitted_amino_acids,
            amino_acid_bias=design_settings.binder.amino_acid_bias,
            position_omits=design_settings.binder.position_omits,
            multi_chain_binders=multi_chain_binders,
        )
    if not mpnn_weights:
        return None
    return ProteinMPNNSequenceModel(
        data_dir=mpnn_weights,
        max_cache_size=16,
        model_name=settings.get('mpnn_model', 'v_48_020'),
        variant=settings.get('mpnn_variant', 'negative'),
        omitted_amino_acids=design_settings.binder.omitted_amino_acids,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        position_omits=design_settings.binder.position_omits,
        multi_chain_binders=multi_chain_binders,
        length_bucket_size=length_bucket_size,
        target_pad_length=target_pad_length,
    )

def run_campaign(settings: dict, project_folder: str, af2_weights: str | None=None, mpnn_weights: str | None=None, key: jax.Array | None=None, max_trajectories: int | None=None, metadata: dict[str, str] | None=None) -> int:
    from bindcraft.af import accel
    fast_kernels = resolve_fast_kernels(settings)
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        _accel_metal.enable_metal_threefry(fast_kernels)
    with accel.fast_kernels_context(fast_kernels):
        if max_trajectories is None:
            max_trajectories = settings.get('max_trajectories')
        key = jax.random.PRNGKey(settings.get('campaign_seed') or 0) if key is None else key
        selected_models = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)
        if selected_models.validation_pool_exhausted:
            print(f'validation held out on the monomer pool {selected_models.validation_models}: the {len(selected_models.design_models)} design models leave nothing of the multimer pool for a held-out validation set', flush=True)
        subbatch_size = settings.get('subbatch_size', 'auto')
        attention_backend = settings.get('attention_backend', 'auto')
        use_cueq = bool(settings.get('use_cueq', False))
        use_remat = bool(settings.get('use_remat', True))
        length_bucket_size = campaign_length_bucket(settings)
        design_settings = build_design_settings(settings)
        if speaks_for_the_campaign():
            print_campaign_header(settings, project_folder, design_settings)
        design_plan = campaign_design_plan(settings)
        multi_chain_binders, target_pad_length = design_plan.multi_chain_binders, design_plan.target_pad_length
        alphafold_model = campaign_design_model(design_plan, selected_models.design_models, af2_weights, settings)
        refuse_predictor_without_distogram(settings, alphafold_model)
        mpnn_model = campaign_redesign_model(settings, design_settings, mpnn_weights, multi_chain_binders, length_bucket_size, target_pad_length)
        try:
            build_validation_model = lambda validation_models: AlphaFoldDesignModel(presets=validation_models, data_dir=af2_weights, max_cache_size=16, num_recycle=settings.get('validation_recycles', 3), cyclic_offset_mode=resolve_cyclic_offset_mode(settings), subbatch_size=subbatch_size, attention_backend=attention_backend, use_cueq=use_cueq, use_remat=use_remat, length_bucket_size=length_bucket_size, dropout=False, multi_chain_binders=multi_chain_binders, target_pad_length=target_pad_length, fast_kernels=fast_kernels, is_validation=True)
            validation_model = build_validation_model(selected_models.validation_models) if mpnn_model else None
            if mpnn_model is None and max_trajectories is None:
                max_trajectories = DEFAULT_TRAJECTORY_ONLY_BUDGET
            arms = parameter_sweep_arms(settings)
            if not arms:
                return run_campaign_arm(settings, project_folder, alphafold_model, validation_model, mpnn_model, key, max_trajectories, build_validation_model, autotune=settings.get('autotune', True), metadata=metadata)
            arm_trajectories = arm_trajectory_budget(max_trajectories, len(arms))
            reached = {}
            for budget in sweep_block_budgets(arm_trajectories, int(parameter_sweep_options(settings)['block_trajectories'])):
                for arm, overrides in arms:
                    arm_settings = {**settings, 'number_of_final_designs': arm_trajectories * int(settings.get('kept_sequences', DEFAULT_SETTINGS['kept_sequences'])), **overrides}
                    print(f"\n=== sweep arm {arm} | {overrides or 'campaign settings'} | through trajectory {budget} of {arm_trajectories} ===", flush=True)
                    reached[arm] = run_campaign_arm(arm_settings, os.path.join(project_folder, arm), alphafold_model, validation_model, mpnn_model, key, budget, build_validation_model, autotune=False, closing=False, metadata=metadata)
                if speaks_for_the_campaign():
                    print(f'sweep record: {write_sweep_record(project_folder, design_settings, arms)}', flush=True)
            return sum(reached.values())
        finally:
            if mpnn_model is not None and hasattr(mpnn_model, 'close'):
                mpnn_model.close()

def launch_campaign(settings_path: str, setting_overrides: list[str] | tuple[str, ...]=(), metadata_path: str | None=None, af2_weights: str | None=None, mpnn_weights: str | None=None) -> int:
    from bindcraft.af import accel
    settings = cleaned_campaign_settings(read_settings(settings_path, parse_setting_overrides(setting_overrides)))
    fast_kernels = resolve_fast_kernels(settings)
    if _apple.is_metal_backend():
        from bindcraft import _accel_metal
        _accel_metal.enable_metal_threefry(fast_kernels)
    with accel.fast_kernels_context(fast_kernels):
        metadata = {**settings_provenance(settings, tuple(setting_overrides)), **(read_campaign_metadata(metadata_path) or {})}
        project_folder = settings.get('project_folder', DEFAULT_PROJECT_FOLDER)
        if af2_weights is None or mpnn_weights is None:
            resolved_af2_weights, resolved_mpnn_weights = model_weights()
            af2_weights = resolved_af2_weights if af2_weights is None else af2_weights
            mpnn_weights = resolved_mpnn_weights if mpnn_weights is None else mpnn_weights
        loaded_checkpoints = preflight_campaign(settings, project_folder, af2_weights, mpnn_weights)
        if not running_as_design_worker():
            write_campaign_metadata(project_folder, settings, settings_path, loaded_checkpoints, metadata)
        worker_status = dispatch_design_workers(settings, os.path.join(project_folder, 'workers'), design_residue_count(settings), worker_arguments=('--metadata', str(metadata_path)) if metadata_path else (), trajectory_budget=campaign_trajectory_budget(settings))
        if worker_status is not None:
            if parameter_sweep_arms(settings):
                print(f'sweep record: {write_sweep_record(project_folder, build_design_settings(settings), parameter_sweep_arms(settings))}', flush=True)
            return worker_status
        run_campaign(settings, project_folder, af2_weights=af2_weights, mpnn_weights=mpnn_weights, metadata=metadata)
        return 0


def _prime_warmup_microkernels(design_settings, p_states: dict, losses: dict, multi_chain_binders: tuple, key: jax.Array) -> None:
    """Prime small JAX kernels (Optax SGD update, JIT mutate loss & sampler, stage filters) during `warmup`."""
    import jax.numpy as jnp
    import numpy as np
    from bindcraft.filters import design_stage_filters, evaluate_design_filters
    from bindcraft.loss import compiled_weighted_design_loss
    from bindcraft.prediction import collect_shared_chains
    from bindcraft.protein import ATOM_INDEX, StructurePrediction, is_binder_chain
    from bindcraft.sequence_optimization import LogitSequenceOptimizer, SemigreedySequenceSampler

    # 1. Shared Optax SGD sequence optimizer update kernel (reused across screen/refine/anneal/harden)
    try:
        opt = LogitSequenceOptimizer(iterations=10, multi_chain_binders=multi_chain_binders)
        chain_names, shared = collect_shared_chains(p_states)
        fake_grads = {n: [jnp.zeros_like(shared[n].sequence)] for n in chain_names}
        opt.update_sequence(p_states, fake_grads)
    except Exception as exc:
        print(f'warmup microkernel (optimizer) skipped: {exc}', flush=True)

    # 2. Synthetic resolved StructurePredictions matching exact chain shapes & AF2 metric dtypes
    #    (atom_mask=True + non-degenerate coordinates near target so i_pDAE / RMSD / contact kernels trace!)
    try:
        needs_dgram = any(name.partition('.')[0] in DISTOGRAM_DEPENDENT_LOSSES for name in losses)
        resolved_states = {}
        dummy_preds = {}
        for sname, comp in p_states.items():
            # Anchor synthetic binder coordinates within contact cutoff (~5 A) of the target centroid
            anchor = np.zeros((3,), dtype=np.float32)
            for cname, prot in comp.items():
                if not is_binder_chain(cname):
                    ca_mask = np.asarray(prot.atom_mask[:, ATOM_INDEX['CA']], dtype=bool)
                    if ca_mask.any():
                        anchor = np.asarray(prot.atoms[:, ATOM_INDEX['CA']], dtype=np.float32)[ca_mask].mean(axis=0) + np.array([5.0, 0.0, 0.0], dtype=np.float32)
                        break
            resolved_comp = {}
            for cname, prot in comp.items():
                if is_binder_chain(cname) and not bool(jnp.any(prot.atom_mask)):
                    n_res = len(prot)
                    idx = np.arange(n_res, dtype=np.float32)
                    atoms_np = np.zeros(prot.atoms.shape, dtype=np.float32)
                    atoms_np[:, ATOM_INDEX['N']] = anchor + np.stack([idx * 3.8, np.sin(idx), np.cos(idx)], axis=-1)
                    atoms_np[:, ATOM_INDEX['CA']] = anchor + np.stack([idx * 3.8 + 1.4, np.sin(idx) + 0.4, np.cos(idx) + 0.2], axis=-1)
                    atoms_np[:, ATOM_INDEX['C']] = anchor + np.stack([idx * 3.8 + 2.8, np.sin(idx) - 0.2, np.cos(idx) + 0.1], axis=-1)
                    atoms_np[:, ATOM_INDEX['O']] = anchor + np.stack([idx * 3.8 + 3.0, np.sin(idx) - 1.2, np.cos(idx) + 0.4], axis=-1)
                    atoms_np[:, ATOM_INDEX['CB']] = anchor + np.stack([idx * 3.8 + 1.4, np.sin(idx) + 1.5, np.cos(idx) - 0.5], axis=-1)
                    mask_np = np.zeros(prot.atom_mask.shape, dtype=bool)
                    for aname in ('N', 'CA', 'C', 'O', 'CB'):
                        mask_np[:, ATOM_INDEX[aname]] = True
                    resolved_comp[cname] = prot.replace(
                        atoms=jnp.asarray(atoms_np, dtype=prot.atoms.dtype),
                        atom_mask=jnp.asarray(mask_np, dtype=bool),
                    )
                else:
                    resolved_comp[cname] = prot
            resolved_states[sname] = resolved_comp
            total_res = sum(len(p) for p in resolved_comp.values())
            metrics = {
                'plddt': jnp.full((total_res,), 0.8, dtype=jnp.float32),
                'ptm': jnp.asarray(0.7, dtype=jnp.float32),
                'iptm': jnp.asarray(0.7, dtype=jnp.float32),
                'iptm_per_residue': jnp.full((total_res,), 0.7, dtype=jnp.float32),
                'pae': jnp.full((total_res, total_res), 5.0, dtype=jnp.float32),
                'experimentally_resolved_ca': jnp.ones((total_res,), dtype=jnp.float32),
            }
            if needs_dgram and total_res <= 768:
                metrics['distogram'] = jnp.zeros((total_res, total_res, 64), dtype=jnp.float32)
            dummy_preds[sname] = StructurePrediction(protein_complex=resolved_comp, metrics=metrics)
        loss_val = compiled_weighted_design_loss(losses, resolved_states, dummy_preds)
        sampler = SemigreedySequenceSampler(
            key=key,
            multi_chain_binders=multi_chain_binders,
            mutation_weighting='plddt' if len(design_settings.prepared_states) > 1 else 'interface_iptm',
        )
        sampler.select_best_sequence(loss_val, dummy_preds)
        proposed = sampler.propose_sequence_mutation(resolved_states)
        compiled_weighted_design_loss(losses, proposed, dummy_preds)
        with _filter_pass_cache():
            scored_trajectory_metrics(design_settings, resolved_states, dummy_preds)
            if validates_unbound_binder(design_settings.filters) and BINDER_ALONE not in dummy_preds:
                first_comp = next(iter(resolved_states.values()))
                b_only = {c: p for c, p in first_comp.items() if c in design_settings.binder_chains}
                if b_only:
                    b_len = sum(len(p) for p in b_only.values())
                    eval_states = {**resolved_states, BINDER_ALONE: b_only}
                    eval_preds = {
                        **dummy_preds,
                        BINDER_ALONE: StructurePrediction(
                            protein_complex=b_only,
                            metrics={'plddt': jnp.full((b_len,), 0.8, dtype=jnp.float32)},
                        ),
                    }
                    final_filters = design_stage_filters(design_settings, eval_states, 'final', campaign_filters=design_settings.filters)
                    evaluate_design_filters(final_filters, eval_states, eval_preds)
    except Exception as exc:
        print(f'warmup microkernel (mutate/filters) skipped: {exc}', flush=True)


def warmup_campaign(settings_path: str, setting_overrides: list[str] | tuple[str, ...]=(), af2_weights: str | None=None, mpnn_weights: str | None=None) -> int:
    """Pre-compile a campaign's design, ProteinMPNN, and validation XLA graphs into the persistent cache."""
    if _apple.is_metal_backend():
        print('warmup skipped on Apple Silicon Metal: Metal backend does not use a persistent XLA disk cache', flush=True)
        return 0
    from bindcraft.af import accel
    settings = cleaned_campaign_settings(read_settings(settings_path, parse_setting_overrides(setting_overrides)))
    fast_kernels = resolve_fast_kernels(settings)
    with accel.fast_kernels_context(fast_kernels):
        if af2_weights is None or mpnn_weights is None:
            resolved_af2_weights, resolved_mpnn_weights = model_weights()
            af2_weights = resolved_af2_weights if af2_weights is None else af2_weights
            mpnn_weights = resolved_mpnn_weights if mpnn_weights is None else mpnn_weights
        selected_models = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)
        design_plan = campaign_design_plan(settings)
        design_settings = design_plan.design_settings
        alphafold_model = campaign_design_model(design_plan, selected_models.design_models, af2_weights, settings)
        refuse_predictor_without_distogram(settings, alphafold_model)
        mpnn_model = None
        validation_model = None
        if not settings.get('trajectory_only'):
            mpnn_model = campaign_redesign_model(settings, design_settings, mpnn_weights, design_plan.multi_chain_binders, design_plan.length_bucket_size, design_plan.target_pad_length)
            validation_model = AlphaFoldDesignModel(
                presets=selected_models.validation_models,
                data_dir=af2_weights,
                max_cache_size=16,
                num_recycle=settings.get('validation_recycles', 3),
                cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
                subbatch_size=design_plan.subbatch_size,
                attention_backend=design_plan.attention_backend,
                use_cueq=design_plan.use_cueq,
                use_remat=design_plan.use_remat,
                length_bucket_size=design_plan.length_bucket_size,
                dropout=False,
                multi_chain_binders=design_plan.multi_chain_binders,
                target_pad_length=design_plan.target_pad_length,
                fast_kernels=fast_kernels,
                is_validation=True,
            )
        # Enumerate every reachable (grad_bucket, predict_complex_buckets) combination across binder_lengths.
        # Necessary because _predict_complex pads (binder + target) together when target_pad_length == 0,
        # so one binder bucket can straddle two distinct complex predict buckets (e.g. 192 and 224 on PD-L1).
        bucket_size = design_plan.length_bucket_size
        target_lens = tuple(len(p) for _, p in sorted(prepare_targets(design_settings, longest_crop=True).items()))
        binder_copies = max(1, int(design_settings.binder.copies))
        needs_unbound_val = (
            validates_unbound_binder(design_settings.filters)
            or any(BINDER_ALONE in group for group in design_settings.binder_shapes)
        )
        lengths = design_settings.binder.lengths
        if lengths:
            by_shape: dict[tuple, int] = {}
            for length in lengths:
                length_i = int(length)
                grad_b = padded_prediction_length(length_i, bucket_size)
                if design_plan.target_pad_length:
                    pred_bs = tuple(padded_prediction_length(binder_copies * grad_b + padded_prediction_length(tl, bucket_size), bucket_size) for tl in target_lens)
                else:
                    pred_bs = tuple(padded_prediction_length(binder_copies * length_i + tl, bucket_size) for tl in target_lens)
                unbound_b = padded_prediction_length(binder_copies * length_i, bucket_size) if needs_unbound_val else 0
                by_shape.setdefault((grad_b, pred_bs, unbound_b), length_i)
            rep_lengths = tuple(by_shape[k] for k in sorted(by_shape))
        else:
            rep_lengths = (None,)
        design_reps = _representative_models_by_family(alphafold_model, selected_models.design_models)
        val_reps = _representative_models_by_family(validation_model, selected_models.validation_models) if validation_model is not None else ()
        seq_candidates = int(settings.get('sequence_candidates', DEFAULT_SETTINGS['sequence_candidates']))
        warmed_grad_buckets: set = set()
        warmed_pred_shapes: set = set()
        warmed_val_shapes: set = set()
        warmed_mpnn_shapes: set = set()
        detarget_states = {state.name for state in design_settings.prepared_states if state.objective == 'detarget'}
        t_start = time.perf_counter()
        key = jax.random.PRNGKey(settings.get('campaign_seed') or 0)
        for rep_len in rep_lengths:
            ds_override = build_design_settings({**settings, 'binder_lengths': [rep_len, rep_len]}) if rep_len is not None else design_settings
            p_states, _mcb, losses = initialize_design_trajectory(ds_override, jax.random.split(key)[0])
            grad_bucket = _padded_state_shape_key(pad_design_chains(p_states, bucket_size, design_plan.target_pad_length)) if rep_len is not None else 'scaffold'
            t0 = time.perf_counter()
            if grad_bucket not in warmed_grad_buckets:
                for active_states, active_losses in _single_state_gradient_slices(p_states, losses):
                    for d_rep in design_reps:
                        alphafold_model.sequence_gradients(active_states, active_losses, model=d_rep, compile_only=True, compile_blocking=True)
                warmed_grad_buckets.add(grad_bucket)
            t1 = time.perf_counter()
            pred_key = _predict_state_lengths(p_states, bucket_size, design_plan.target_pad_length)
            if pred_key not in warmed_pred_shapes:
                for d_rep in design_reps:
                    alphafold_model.predict(p_states, model=d_rep, compile_only=True, compile_blocking=True)
                warmed_pred_shapes.add(pred_key)
            t2 = time.perf_counter()
            val_s = 0.0
            if validation_model is not None:
                v_states = _validation_warmup_states(ds_override, key, 0)
                val_key = _predict_state_lengths(v_states, bucket_size, design_plan.target_pad_length)
                if val_key not in warmed_val_shapes:
                    for val_rep in val_reps:
                        validation_model.predict(v_states, model=val_rep, compile_only=True, compile_blocking=True)
                    warmed_val_shapes.add(val_key)
                val_s = time.perf_counter() - t2
            mpnn_s = 0.0
            if mpnn_model is not None and seq_candidates > 0:
                decode_states = {n: c for n, c in p_states.items() if n != BINDER_ALONE and n not in detarget_states}
                if decode_states:
                    tied_mode = bool(len(decode_states) > 1 and settings.get('multitarget_tied_redesign', True))
                    mpnn_key = _mpnn_warmup_signature(decode_states, bucket_size, design_plan.target_pad_length, tied_mode, seq_candidates)
                    if mpnn_key not in warmed_mpnn_shapes:
                        t3 = time.perf_counter()
                        if tied_mode:
                            mpnn_model.predict_tied_candidates(decode_states, candidate_count=seq_candidates)
                        else:
                            rotation = tuple(decode_states)
                            assigned = [rotation[i % len(rotation)] for i in range(seq_candidates)]
                            for state_name in rotation:
                                cnt = assigned.count(state_name)
                                if cnt > 0:
                                    mpnn_model.predict_candidates({state_name: decode_states[state_name]}, candidate_count=cnt)
                        warmed_mpnn_shapes.add(mpnn_key)
                        mpnn_s = time.perf_counter() - t3
            t4 = time.perf_counter()
            if fast_kernels:
                _prime_warmup_microkernels(ds_override, p_states, losses, _mcb, key)
            micro_s = time.perf_counter() - t4
            label = f'binder_len={rep_len}' if rep_len is not None else 'scaffold'
            print(f'warmup [{label}]: design_grad={t1 - t0:.1f}s design_pred={t2 - t1:.1f}s val_pred={val_s:.1f}s mpnn={mpnn_s:.1f}s micro={micro_s:.1f}s', flush=True)
        if mpnn_model is not None and hasattr(mpnn_model, 'close'):
            mpnn_model.close()
        print(f'warmup complete in {time.perf_counter() - t_start:.1f}s', flush=True)
        return 0

@dataclass
class CampaignDesignPlan:
    design_settings: object
    subbatch_size: int | None | str
    attention_backend: str
    use_cueq: bool
    use_remat: bool
    length_bucket_size: int
    multi_chain_binders: tuple
    target_pad_length: int
    fast_kernels: bool = True

def campaign_design_plan(settings: dict) -> CampaignDesignPlan:
    length_bucket_size = campaign_length_bucket(settings)
    design_settings = build_design_settings(settings)
    target_lengths = {len(protein) for protein in prepare_targets(design_settings, longest_crop=True).values()}
    return CampaignDesignPlan(design_settings=design_settings,
                              subbatch_size=settings.get('subbatch_size', 'auto'),
                              attention_backend=settings.get('attention_backend', 'auto'),
                              use_cueq=bool(settings.get('use_cueq', False)),
                              use_remat=bool(settings.get('use_remat', True)),
                              length_bucket_size=length_bucket_size,
                              multi_chain_binders=(design_settings.binder_chains,) if design_settings.binder.copies > 1 and design_settings.oligomer_tie == 'symmetric' else (),
                              target_pad_length=padded_prediction_length(max(target_lengths), length_bucket_size) if len(target_lengths) > 1 else 0,
                              fast_kernels=resolve_fast_kernels(settings))

def campaign_design_model(design_plan: CampaignDesignPlan, design_models, af2_weights: str | None, settings: dict) -> AlphaFoldDesignModel:
    return AlphaFoldDesignModel(presets=design_models, data_dir=af2_weights, max_cache_size=16,
                                num_recycle=settings.get('design_recycles', DEFAULT_SETTINGS['design_recycles']),
                                models=design_models, cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
                                subbatch_size=design_plan.subbatch_size, attention_backend=design_plan.attention_backend,
                                use_cueq=design_plan.use_cueq, use_remat=design_plan.use_remat, length_bucket_size=design_plan.length_bucket_size,
                                multi_chain_binders=design_plan.multi_chain_binders,
                                target_pad_length=design_plan.target_pad_length,
                                amino_acid_bias=design_plan.design_settings.binder.amino_acid_bias,
                                fast_kernels=design_plan.fast_kernels)
