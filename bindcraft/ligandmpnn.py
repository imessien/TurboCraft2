import atexit
import json
import os
import subprocess
import tempfile
import threading
import weakref
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from bindcraft.model_weights import (
    DEFAULT_LIGANDMPNN_MODEL,
    LIGANDMPNN_VARIANT,
    resolve_ligandmpnn_checkpoint,
    resolve_ligandmpnn_dir,
    resolve_ligandmpnn_model_name,
    resolve_ligandmpnn_python,
)
from bindcraft.prediction import ProteinPredictor, concatenate_chain_arrays, residue_chain_ids, split_residue_arrays_by_chain
from bindcraft.protein import (
    AMINO_ACIDS,
    Protein,
    ProteinStates,
    ResidueFlags,
    StructurePrediction,
    StructurePredictions,
    has_residue_flag,
    has_resolved_atom,
    is_binder_chain,
)
from bindcraft.proteinmpnn import TIED_STATE_SEPARATION_ANGSTROMS
from bindcraft.sequence_optimization import OMITTED_AMINO_ACID_LOGIT

_LIGANDMPNN_ALPHABET = 'ACDEFGHIKLMNPQRSTVWYX'
_BC_TO_LIGANDMPNN = np.asarray([_LIGANDMPNN_ALPHABET.index(aa) for aa in AMINO_ACIDS], dtype=np.int64)
_LIGANDMPNN_TO_BC = np.asarray([AMINO_ACIDS.index(aa) if aa in AMINO_ACIDS else 0 for aa in _LIGANDMPNN_ALPHABET], dtype=np.int64)
_LIGANDMPNN_OMIT_BIAS = -1e8
_WORKER_SCRIPT = str(Path(__file__).resolve().with_name('_ligandmpnn_worker.py'))


def _terminate_worker_ref(worker_ref: weakref.ReferenceType) -> None:
    model = worker_ref()
    if model is not None:
        model.close()


def _ligandmpnn_symmetry_spec(
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    chain_groups: tuple[tuple[str, ...], ...],
    chain_mask: np.ndarray,
) -> tuple[list[list[int]], list[list[float]]]:
    chain_offsets: dict[str, int] = {}
    offset = 0
    for name, length in zip(chain_names, chain_lengths):
        chain_offsets[name] = offset
        offset += length
    symmetry_residues: list[list[int]] = []
    symmetry_weights: list[list[float]] = []
    chain_set = set(chain_names)
    for group in chain_groups:
        if len(group) < 2 or not set(group) <= chain_set:
            continue
        group_len = chain_lengths[chain_names.index(group[0])]
        for position in range(group_len):
            indices = [chain_offsets[name] + position for name in group]
            if any(chain_mask[index] > 0.5 for index in indices):
                symmetry_residues.append(indices)
                weight = 1.0 / float(len(indices))
                symmetry_weights.append([weight] * len(indices))
    if not symmetry_residues:
        return [[]], [[]]
    return symmetry_residues, symmetry_weights


def _build_ligandmpnn_bias(
    chain_names: tuple[str, ...],
    chain_lengths: tuple[int, ...],
    sequence_bc: np.ndarray,
    chain_mask: np.ndarray,
    omitted_amino_acids: str,
    amino_acid_bias: dict[str, float],
    position_omits: dict[int, str],
    temperature: float,
) -> np.ndarray:
    total_length = sum(chain_lengths)
    bias = np.zeros((total_length, 21), dtype=np.float32)
    bias[:, 20] = _LIGANDMPNN_OMIT_BIAS
    global_bias = np.zeros((21,), dtype=np.float32)
    global_bias[20] = _LIGANDMPNN_OMIT_BIAS
    for aa, value in amino_acid_bias.items():
        if aa in _LIGANDMPNN_ALPHABET[:20]:
            global_bias[_LIGANDMPNN_ALPHABET.index(aa)] = float(value) * float(temperature)
    for aa in omitted_amino_acids:
        if aa in _LIGANDMPNN_ALPHABET[:20]:
            global_bias[_LIGANDMPNN_ALPHABET.index(aa)] = _LIGANDMPNN_OMIT_BIAS
    designed = chain_mask > 0.5
    bias[designed] = global_bias
    omitted_in_logits = sequence_bc <= (OMITTED_AMINO_ACID_LOGIT / 2.0)
    if omitted_in_logits.any():
        row_idx, bc_aa_idx = np.nonzero(omitted_in_logits & designed[:, None])
        bias[row_idx, _BC_TO_LIGANDMPNN[bc_aa_idx]] = _LIGANDMPNN_OMIT_BIAS
    if position_omits:
        offset = 0
        for name, length in zip(chain_names, chain_lengths):
            base_name = name.split('.', 1)[0]
            if is_binder_chain(base_name):
                for pos, omitted_aas in position_omits.items():
                    if 1 <= pos <= length:
                        row = offset + pos - 1
                        if designed[row]:
                            for aa in omitted_aas:
                                if aa in _LIGANDMPNN_ALPHABET[:20]:
                                    bias[row, _LIGANDMPNN_ALPHABET.index(aa)] = _LIGANDMPNN_OMIT_BIAS
            offset += length
    return bias


class LigandMPNNSequenceModel(ProteinPredictor):
    def __init__(
        self,
        model_name: str = DEFAULT_LIGANDMPNN_MODEL,
        temperature: float = 0.1,
        key: Array | None = None,
        checkpoint_path: str | None = None,
        ligandmpnn_dir: str | None = None,
        python_executable: str | None = None,
        omitted_amino_acids: str = '',
        amino_acid_bias: dict[str, float] | None = None,
        position_omits: dict[int, str] | None = None,
        multi_chain_binders: tuple[tuple[str, ...], ...] = (),
    ):
        self.variant = LIGANDMPNN_VARIANT
        self.model_name = resolve_ligandmpnn_model_name({'ligandmpnn_checkpoint': checkpoint_path}, model_name=model_name)
        self.temperature = float(temperature)
        self.key = jax.random.PRNGKey(0) if key is None else key
        self.omitted_amino_acids = str(omitted_amino_acids or '')
        self.amino_acid_bias = dict(amino_acid_bias or {})
        self.position_omits = {int(pos): str(aas) for pos, aas in (position_omits or {}).items()}
        self.multi_chain_binders = tuple(multi_chain_binders)
        resolved_dir = resolve_ligandmpnn_dir(ligandmpnn_dir)
        if not resolved_dir:
            raise FileNotFoundError('LigandMPNN source directory not found; set ligandmpnn_dir or BINDCRAFT_LIGANDMPNN_DIR')
        self.ligandmpnn_dir = resolved_dir
        resolved_ckpt = resolve_ligandmpnn_checkpoint(
            {'ligandmpnn_dir': self.ligandmpnn_dir, 'ligandmpnn_checkpoint': checkpoint_path},
            model_name=self.model_name,
            configured_path=checkpoint_path,
        )
        if not resolved_ckpt or not os.path.isfile(resolved_ckpt):
            raise FileNotFoundError(f'LigandMPNN checkpoint not found: {resolved_ckpt}')
        self.checkpoint_path = resolved_ckpt
        resolved_python = resolve_ligandmpnn_python(python_executable)
        if not resolved_python or not os.path.isfile(resolved_python):
            raise FileNotFoundError(f'PyTorch Python executable for LigandMPNN not found: {resolved_python}')
        self.python_executable = resolved_python
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._last_log_probs: np.ndarray | None = None
        atexit.register(_terminate_worker_ref, weakref.ref(self))

    def _ensure_worker(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = {
            **os.environ,
            'CUDA_VISIBLE_DEVICES': '',
            'OMP_NUM_THREADS': os.environ.get('BINDCRAFT_LIGANDMPNN_THREADS', '4'),
            'MKL_NUM_THREADS': os.environ.get('BINDCRAFT_LIGANDMPNN_THREADS', '4'),
        }
        proc = subprocess.Popen(
            [self.python_executable, _WORKER_SCRIPT, '--serve', self.ligandmpnn_dir, self.checkpoint_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        if ready != 'READY':
            stderr = proc.stderr.read() if proc.stderr is not None else ''
            proc.terminate()
            raise RuntimeError(f'LigandMPNN worker failed to start (got {ready!r}): {stderr.strip()}')
        self._proc = proc
        return proc

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def _invoke_worker(self, payload: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        with self._lock:
            proc = self._ensure_worker()
            assert proc.stdin is not None and proc.stdout is not None
            with tempfile.TemporaryDirectory(prefix='bindcraft_lmpnn_') as tmpdir:
                req_path = os.path.join(tmpdir, 'req.npz')
                resp_path = os.path.join(tmpdir, 'resp.npz')
                np.savez(req_path, **payload)
                proc.stdin.write(json.dumps({'req': req_path, 'resp': resp_path}) + '\n')
                proc.stdin.flush()
                status = proc.stdout.readline().strip()
                if status != 'OK':
                    stderr = ''
                    if proc.poll() is not None and proc.stderr is not None:
                        stderr = proc.stderr.read().strip()
                    self._proc = None
                    raise RuntimeError(f'LigandMPNN worker request failed ({status!r}): {stderr}')
                with np.load(resp_path, allow_pickle=False) as resp:
                    return {name: np.array(resp[name]) for name in resp.files}

    def predict(self, protein_states: ProteinStates, model: str | None = None) -> StructurePredictions:
        return self.predict_candidates(protein_states, model)[0]

    def predict_candidates(self, protein_states: ProteinStates, model: str | None = None, candidate_count: int = 1) -> list[StructurePredictions]:
        if model not in (None, self.model_name):
            raise ValueError(f'LigandMPNN loaded {self.model_name!r} and cannot redesign with {model!r}')
        if candidate_count <= 0:
            return []
        decoded = {name: self._predict_complex(protein_complex, candidate_count=candidate_count) for name, protein_complex in protein_states.items()}
        return [{name: candidates[candidate_index] for name, candidates in decoded.items()} for candidate_index in range(candidate_count)]

    def predict_tied_candidates(self, protein_states: ProteinStates, candidate_count: int = 1) -> list[StructurePredictions]:
        if candidate_count <= 0:
            return []
        state_names = tuple(sorted(protein_states))
        shared_chain_names = tuple(sorted(set.intersection(*(set(protein_complex) for protein_complex in protein_states.values()))))
        separated_complex = {
            f'{chain_name}.{state_name}': protein.replace(
                atoms=protein.atoms.astype(jnp.float32) + jnp.asarray([state_index * TIED_STATE_SEPARATION_ANGSTROMS, 0.0, 0.0], dtype=jnp.float32)
            )
            for state_index, state_name in enumerate(state_names)
            for chain_name, protein in protein_states[state_name].items()
        }
        decode_chain_groups = tuple(
            tuple(f'{chain_name}.{state_name}' for chain_name in chain_group for state_name in state_names)
            for chain_group in (self.multi_chain_binders or tuple((name,) for name in shared_chain_names))
        )
        decoded = self._predict_complex(separated_complex, chain_groups=decode_chain_groups, candidate_count=candidate_count)
        return [
            {
                state_name: StructurePrediction(
                    protein_complex={
                        chain_name: protein.replace(sequence=candidate.protein_complex[f'{chain_name}.{state_name}'].sequence)
                        for chain_name, protein in protein_states[state_name].items()
                    },
                    metrics=candidate.metrics,
                )
                for state_name in state_names
            }
            for candidate in decoded
        ]

    def _predict_complex(
        self,
        protein_complex: dict[str, Protein],
        chain_groups: tuple[tuple[str, ...], ...] = (),
        candidate_count: int = 1,
    ) -> list[StructurePrediction]:
        chain_names = tuple(sorted(protein_complex))
        chain_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        chain_arrays = concatenate_chain_arrays(chain_names, protein_complex, 'atoms', 'atom_mask', 'residue_index', 'flags', 'sequence')
        atoms = np.asarray(chain_arrays['atoms'], dtype=np.float32)
        atom_mask = np.asarray(chain_arrays['atom_mask'], dtype=np.float32)
        residue_index = np.asarray(chain_arrays['residue_index'], dtype=np.int32)
        flags = chain_arrays['flags']
        sequence_bc = np.asarray(chain_arrays['sequence'], dtype=np.float32)
        resolved_ca_mask = np.asarray(has_resolved_atom(chain_arrays['atom_mask'], 'CA'), dtype=np.float32)
        chain_mask = np.asarray(has_residue_flag(flags, ResidueFlags.DESIGN), dtype=np.float32) * resolved_ca_mask
        chain_labels = np.asarray(residue_chain_ids(chain_lengths), dtype=np.int32)
        s_lmpnn = _BC_TO_LIGANDMPNN[np.argmax(sequence_bc, axis=-1)]
        bias = _build_ligandmpnn_bias(
            chain_names,
            chain_lengths,
            sequence_bc,
            chain_mask,
            self.omitted_amino_acids,
            self.amino_acid_bias,
            self.position_omits,
            self.temperature,
        )
        symmetry_residues, symmetry_weights = _ligandmpnn_symmetry_spec(
            chain_names,
            chain_lengths,
            chain_groups or self.multi_chain_binders,
            chain_mask,
        )
        self.key, draw_key = jax.random.split(self.key)
        seed = int(jax.random.randint(draw_key, (), 0, 2**31 - 1))
        result = self._invoke_worker(
            {
                'xyz_37': atoms,
                'xyz_37_m': atom_mask,
                'S': s_lmpnn,
                'mask': resolved_ca_mask,
                'chain_mask': chain_mask,
                'R_idx': residue_index,
                'chain_labels': chain_labels,
                'bias': bias,
                'temperature': np.asarray(self.temperature, dtype=np.float32),
                'candidate_count': np.asarray(candidate_count, dtype=np.int32),
                'seed': np.asarray(seed, dtype=np.int64),
                'symmetry_residues': np.asarray(json.dumps(symmetry_residues)),
                'symmetry_weights': np.asarray(json.dumps(symmetry_weights)),
            }
        )
        self._last_log_probs = result['log_probs']
        sampled_bc_idx = _LIGANDMPNN_TO_BC[np.clip(result['S'], 0, 20)]
        updated_sequences = jnp.asarray(np.eye(20, dtype=np.float16)[sampled_bc_idx])
        scores = jnp.asarray(result['score'], dtype=jnp.float32)
        seqids = jnp.asarray(result['seqid'], dtype=jnp.float32)
        redesigned_chain_arrays = [
            split_residue_arrays_by_chain(chain_names, chain_lengths, sequence=updated_sequences[candidate_index])
            for candidate_index in range(candidate_count)
        ]
        return [
            StructurePrediction(
                protein_complex={
                    name: protein_complex[name].replace(sequence=candidate[name]['sequence'])
                    for name in chain_names
                },
                metrics={'score': scores[candidate_index], 'seqid': seqids[candidate_index]},
            )
            for candidate_index, candidate in enumerate(redesigned_chain_arrays)
        ]
