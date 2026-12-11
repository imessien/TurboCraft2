import json
import os
import sys
import numpy as np
import torch


def _load_model(lmpnn_dir: str, ckpt_path: str):
    if lmpnn_dir not in sys.path:
        sys.path.insert(0, lmpnn_dir)
    import model_utils

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    atom_context_num = int(ckpt.get('atom_context_num', 25))
    num_edges = int(ckpt.get('num_edges', 32))
    model = model_utils.ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=num_edges,
        device='cpu',
        atom_context_num=atom_context_num,
        model_type='ligand_mpnn',
        ligand_mpnn_use_side_chain_context=True,
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, atom_context_num


def _run_sample(model, atom_context_num: int, req_path: str, resp_path: str) -> None:
    with np.load(req_path, allow_pickle=False) as req:
        xyz_37 = np.asarray(req['xyz_37'], dtype=np.float32)
        xyz_37_m = np.asarray(req['xyz_37_m'], dtype=np.float32)
        s_true = np.asarray(req['S'], dtype=np.int64)
        mask = np.asarray(req['mask'], dtype=np.float32)
        chain_mask = np.asarray(req['chain_mask'], dtype=np.float32)
        r_idx = np.asarray(req['R_idx'], dtype=np.int32)
        chain_labels = np.asarray(req['chain_labels'], dtype=np.int32)
        bias = np.asarray(req['bias'], dtype=np.float32)
        temperature = max(float(req['temperature']), 1e-4)
        candidate_count = max(int(req['candidate_count']), 1)
        seed = int(req['seed'])
        symmetry_residues = json.loads(str(req['symmetry_residues'].item()))
        symmetry_weights = json.loads(str(req['symmetry_weights'].item()))

    length = int(xyz_37.shape[0])
    backbone_x = xyz_37[:, [0, 1, 2, 4], :]

    torch.manual_seed(seed)
    randn = torch.randn((candidate_count, length), dtype=torch.float32)
    feature_dict = {
        'X': torch.from_numpy(backbone_x)[None, ...],
        'xyz_37': torch.from_numpy(xyz_37)[None, ...],
        'xyz_37_m': torch.from_numpy(xyz_37_m)[None, ...],
        'Y': torch.zeros((1, length, atom_context_num, 3), dtype=torch.float32),
        'Y_t': torch.zeros((1, length, atom_context_num), dtype=torch.int32),
        'Y_m': torch.zeros((1, length, atom_context_num), dtype=torch.float32),
        'S': torch.from_numpy(s_true)[None, ...],
        'mask': torch.from_numpy(mask)[None, ...],
        'chain_mask': torch.from_numpy(chain_mask)[None, ...],
        'R_idx': torch.from_numpy(r_idx)[None, ...],
        'chain_labels': torch.from_numpy(chain_labels)[None, ...],
        'bias': torch.from_numpy(bias)[None, ...],
        'randn': randn,
        'temperature': temperature,
        'batch_size': candidate_count,
        'symmetry_residues': symmetry_residues,
        'symmetry_weights': symmetry_weights,
    }
    with torch.inference_mode():
        output = model.sample(feature_dict)
        sampled = output['S'].to(torch.int64)
        log_probs = output['log_probs'].to(torch.float32)

    design_mask = torch.from_numpy((mask > 0.5) & (chain_mask > 0.5))
    orig = torch.from_numpy(s_true)[None, :].repeat(candidate_count, 1)
    selected = torch.where(design_mask[None, :], sampled, orig)

    score_mask = design_mask.to(torch.float32)[None, :]
    denom = float(score_mask.sum().item())
    if denom > 0.0:
        one_hot = torch.nn.functional.one_hot(selected.clamp(0, 20), 21).to(torch.float32)
        nll = -(one_hot * log_probs).sum(-1)
        scores = (nll * score_mask).sum(-1) / denom
        seqid = ((selected == orig).to(torch.float32) * score_mask).sum(-1) / denom
    else:
        scores = torch.zeros((candidate_count,), dtype=torch.float32)
        seqid = torch.ones((candidate_count,), dtype=torch.float32)

    np.savez(
        resp_path,
        S=selected.cpu().numpy().astype(np.int32),
        score=scores.cpu().numpy().astype(np.float32),
        seqid=seqid.cpu().numpy().astype(np.float32),
        log_probs=log_probs.cpu().numpy().astype(np.float32),
    )


def _serve(lmpnn_dir: str, ckpt_path: str) -> int:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model, atom_context_num = _load_model(lmpnn_dir, ckpt_path)
    sys.stdout.write('READY\n')
    sys.stdout.flush()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            _run_sample(model, atom_context_num, payload['req'], payload['resp'])
            sys.stdout.write('OK\n')
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(f'ERR:{type(exc).__name__}: {exc}\n')
            sys.stdout.flush()
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 4 and argv[1] == '--serve':
        return _serve(argv[2], argv[3])
    if len(argv) == 5:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        model, atom_context_num = _load_model(argv[1], argv[2])
        _run_sample(model, atom_context_num, argv[3], argv[4])
        return 0
    sys.stderr.write('usage: _ligandmpnn_worker.py --serve <lmpnn_dir> <ckpt_path>\n')
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
