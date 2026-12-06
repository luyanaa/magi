#!/usr/bin/env python3
"""Read-only MAGI finite-lag closure audit on TDE-RICA occurrences.

Examples:
  python tools/audit_tderica_closure.py --train tr_occ.npy --test te_occ.npy --space occurrence --dt-s 0.5
  python tools/audit_tderica_closure.py --train tr_calcium.npy --test te_calcium.npy --space calcium \
      --basis reviewed_coeff.mat --channel-order ordered_neurons.txt --dt-s 0.5
  python tools/audit_tderica_closure.py --space ladder --data-root ../data_ladder/c_elegans_unified \
      --train-sample-id TRAIN_ID --test-sample-id TEST_ID --basis reviewed_coeff.mat \
      --channel-order ordered_neurons.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT / "diagnostics") not in sys.path:
    sys.path.insert(0, str(ROOT / "diagnostics"))
from spectral_closure_audit import ClosureAuditConfig, audit_occurrences


def _project_calcium(path: Path, basis: Path, channel_order: Path, tderica_dir: Path | None) -> np.ndarray:
    # Reuse the existing MAGI/TDE-RICA fixed basis loader, including channel
    # ordering contract, rather than fitting a new basis on test data.
    from tderica_free_run import _load_fixed_basis
    coeff, reference_names = _load_fixed_basis(basis)
    names = [s.strip() for s in channel_order.read_text().splitlines() if s.strip()]
    if names != reference_names:
        raise ValueError('channel order differs from the reviewed fixed TDE-RICA basis')
    calcium = np.asarray(np.load(path), dtype=float)
    if calcium.ndim != 2 or calcium.shape[0] != coeff.shape[2]:
        raise ValueError('calcium data must have shape (channels, frames) and match the basis')
    if tderica_dir is not None and str(tderica_dir) not in sys.path:
        sys.path.insert(0, str(tderica_dir))
    from tderica import delayembed, project
    signal = calcium.T
    if len(signal) < coeff.shape[1] + 30:
        raise ValueError('recording too short for TDE-RICA projection and closure audit')
    # `project` excludes entire channels with any NaNs in the full embedding.
    # In this first audit we instead fail rather than silently change the basis.
    if not np.isfinite(signal).all():
        raise ValueError('non-finite calcium: use existing MAGI observed_lstsq mask adapter first')
    return project(delayembed(signal, coeff.shape[1]), coeff)

def _fixed_component_projector(coeff: np.ndarray):
    import torch
    from brain_moe_pinn.training.losses import FixedComponentProjector

    components, embed_width, channels = coeff.shape
    design = coeff.transpose(1, 2, 0).reshape(
        embed_width * channels, components)
    projection = np.linalg.pinv(design).T.astype(np.float32, copy=False)
    coefficient_tensor = torch.from_numpy(
        coeff.astype(np.float32, copy=False))
    return FixedComponentProjector(
        torch.from_numpy(projection),
        embed_width,
        channels,
        coefficient_tensor=coefficient_tensor,
        missing_channel_mode='observed_lstsq',
    )


def _manifest_row(root: Path, sample_id: str) -> dict[str, str]:
    from brain_moe_pinn.data.species_dataset import read_manifest

    rows = read_manifest(root / 'manifest.csv')
    matches = [row for row in rows if row.get('sample_id') == sample_id]
    if len(matches) != 1:
        raise ValueError(
            f'{sample_id!r} must identify exactly one row in '
            f'{root / "manifest.csv"}; found {len(matches)}')
    return matches[0]


def _load_ladder_recording(
    root: Path,
    row: dict[str, str],
    channel_names: list[str],
    coeff: np.ndarray,
) -> tuple[object, object, dict[str, object]]:
    import torch
    from brain_moe_pinn.data.species_dataset import SpeciesSignalDataset

    raw_frames = row.get('calcium_frame_count') or row.get('frames')
    if not raw_frames:
        raise ValueError(
            f'{row.get("sample_id", "?")} has no calcium frame count in its manifest')
    frames = int(raw_frames)
    if frames < coeff.shape[1]:
        raise ValueError(
            f'{row.get("sample_id", "?")} has {frames} frames; fixed basis '
            f'requires at least {coeff.shape[1]}')
    raw_dt = row.get('dt_s')
    if raw_dt:
        dt_s = float(raw_dt)
    elif row.get('rate_hz'):
        dt_s = 1.0 / float(row['rate_hz'])
    else:
        raise ValueError(
            f'{row.get("sample_id", "?")} has no dt_s or rate_hz in its manifest')
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError(f'{row.get("sample_id", "?")} has invalid frame dt {dt_s}')

    dataset = SpeciesSignalDataset(
        root,
        modalities=('calcium',),
        seq_len=frames,
        manifest=None,
        rows=[row],
        load_ids=True,
        align_channels=True,
        channel_order=channel_names,
        return_masks=True,
        use_trials=False,
        random_windows=False,
        normalization='none',
    )
    sample = dataset[0]
    signal = sample['calcium']
    mask = sample['calcium_mask'].bool()
    if signal.shape != mask.shape or signal.shape != (len(channel_names), frames):
        raise ValueError(
            f'{row.get("sample_id", "?")} did not align to the fixed '
            f'({len(channel_names)}, {frames}) calcium contract')

    observed = (torch.isfinite(signal) & mask).all(dim=1)
    metadata: dict[str, object] = {
        'sample_id': row.get('sample_id', ''),
        'subject': row.get('subject', ''),
        'origin': row.get('origin', ''),
        'source_dataset': row.get('source_dataset', ''),
        'frames': frames,
        'dt_s': dt_s,
        'aligned_channels': len(channel_names),
        'observed_channels': int(observed.sum().item()),
    }
    return signal, mask, metadata


def _project_ladder_pair(
    train_signal,
    train_mask,
    test_signal,
    test_mask,
    channel_names: list[str],
    coeff: np.ndarray,
    projector,
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    import torch

    train_observed = (
        torch.isfinite(train_signal) & train_mask).all(dim=1)
    test_observed = (
        torch.isfinite(test_signal) & test_mask).all(dim=1)
    common = train_observed & test_observed
    common_np = common.cpu().numpy()
    projection_rank = int(np.linalg.matrix_rank(
        coeff[:, :, common_np].reshape(coeff.shape[0], -1)))
    if projection_rank < coeff.shape[0]:
        raise ValueError(
            f'train/test common fully observed channels provide projection '
            f'rank {projection_rank}/{coeff.shape[0]}')

    common_mask = common.unsqueeze(1)
    with torch.inference_mode():
        train_projected, train_valid = projector(
            train_signal.unsqueeze(0),
            mask=(train_mask & common_mask).unsqueeze(0))
        test_projected, test_valid = projector(
            test_signal.unsqueeze(0),
            mask=(test_mask & common_mask).unsqueeze(0))
    if not bool(train_valid.all()) or not bool(test_valid.all()):
        raise ValueError('shared-channel projection has invalid TDE windows')

    train_occurrences = train_projected[0].transpose(0, 1).cpu().numpy()
    test_occurrences = test_projected[0].transpose(0, 1).cpu().numpy()
    common_names = [
        name for name, keep in zip(channel_names, common_np) if keep
    ]
    return train_occurrences, test_occurrences, common_names, projection_rank


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path)
    p.add_argument('--test', type=Path)
    p.add_argument(
        '--space', choices=('occurrence', 'calcium', 'ladder'),
        default='occurrence')
    p.add_argument('--data-root', type=Path,
                   help='MAGI data ladder root containing manifest.csv')
    p.add_argument('--train-sample-id')
    p.add_argument('--test-sample-id')
    p.add_argument('--basis', type=Path,
                   help='frozen TDE-RICA .mat/.npz basis')
    p.add_argument('--channel-order', type=Path,
                   help='names matching reviewed fixed-basis order')
    p.add_argument('--tderica', type=Path,
                   help='path to sibling TDE-RICA repository')
    p.add_argument('--dt-s', type=float,
                   help='frame interval; derived from manifest in ladder mode')
    p.add_argument('--lags', type=int, nargs='+', default=[1, 2, 4])
    p.add_argument('--history', type=int, default=3)
    p.add_argument('--ridge', type=float, default=1.0)
    p.add_argument('--bootstrap-block', type=int, default=32)
    p.add_argument('--bootstrap-draws', type=int, default=250)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--output', type=Path, default=Path('closure_audit.json'))
    args = p.parse_args()

    ladder_metadata = None
    if args.space == 'ladder':
        if (args.data_root is None or not args.train_sample_id
                or not args.test_sample_id or args.basis is None
                or args.channel_order is None):
            p.error(
                'ladder space requires --data-root, --train-sample-id, '
                '--test-sample-id, --basis, and --channel-order')
        if args.train is not None or args.test is not None or args.dt_s is not None:
            p.error(
                'ladder space reads recordings and dt_s from the manifest; '
                'do not pass --train, --test, or --dt-s')
        from tderica_free_run import _load_fixed_basis
        coeff, reference_names = _load_fixed_basis(args.basis)
        names = [
            value.strip() for value in
            args.channel_order.read_text().splitlines() if value.strip()
        ]
        if names != reference_names:
            p.error(
                'channel order differs from the reviewed fixed TDE-RICA basis')
        root = args.data_root.resolve()
        train_row = _manifest_row(root, args.train_sample_id)
        test_row = _manifest_row(root, args.test_sample_id)
        train_subject = train_row.get('subject', '')
        test_subject = test_row.get('subject', '')
        if not train_subject or not test_subject or train_subject == test_subject:
            p.error(
                'ladder mode requires train and test rows from distinct, '
                'non-empty manifest subjects')
        train_signal, train_mask, train_metadata = _load_ladder_recording(
            root, train_row, names, coeff)
        test_signal, test_mask, test_metadata = _load_ladder_recording(
            root, test_row, names, coeff)
        if not np.isclose(
                train_metadata['dt_s'], test_metadata['dt_s'],
                rtol=1e-6, atol=1e-9):
            p.error(
                f'train/test manifest dt_s differ: '
                f'{train_metadata["dt_s"]} vs {test_metadata["dt_s"]}')
        tr, te, common_names, projection_rank = _project_ladder_pair(
            train_signal, train_mask, test_signal, test_mask,
            names, coeff, _fixed_component_projector(coeff))
        for metadata in (train_metadata, test_metadata):
            metadata['projection_channels'] = len(common_names)
            metadata['projection_rank'] = projection_rank
            metadata['projection'] = 'pairwise_shared_observed_lstsq'
        dt_s = float(train_metadata['dt_s'])
        ladder_metadata = {
            'data_root': str(root),
            'train': train_metadata,
            'test': test_metadata,
            'projection': 'pairwise_shared_observed_lstsq',
            'shared_observed_channel_names': common_names,
            'split_contract': (
                'distinct manifest subjects; basis-source independence is '
                'not inferred by the CLI'),
            'basis_channel_order': str(args.channel_order),
        }
    else:
        if args.train is None or args.test is None or args.dt_s is None:
            p.error(
                'occurrence and calcium spaces require --train, --test, '
                'and --dt-s')
        if (args.data_root is not None or args.train_sample_id is not None
                or args.test_sample_id is not None):
            p.error(
                '--data-root and sample IDs are only valid in ladder space')
        if args.space == 'calcium':
            if args.basis is None or args.channel_order is None:
                p.error('calcium space requires --basis and --channel-order')
            tr = _project_calcium(
                args.train, args.basis, args.channel_order, args.tderica)
            te = _project_calcium(
                args.test, args.basis, args.channel_order, args.tderica)
        else:
            tr = np.load(args.train)
            te = np.load(args.test)
        dt_s = args.dt_s

    conf = ClosureAuditConfig(
        dt_s=dt_s,
        lags=tuple(args.lags),
        history=args.history,
        ridge=args.ridge,
        bootstrap_block=args.bootstrap_block,
        bootstrap_draws=args.bootstrap_draws,
        seed=args.seed,
    )
    result = audit_occurrences(tr, te, conf)
    if ladder_metadata is not None:
        result['source'] = {
            'space': 'ladder',
            'basis': str(args.basis),
            'frozen_basis': True,
            **ladder_metadata,
        }
        result['warnings'].append(
            'Train and test use their shared fully observed neuron subset '
            'for the fixed-basis projection; this does not control '
            'preprocessing, measurement noise, or basis-domain shift.')
    else:
        result['source'] = {
            'train': str(args.train),
            'test': str(args.test),
            'space': args.space,
            'basis': str(args.basis) if args.basis else None,
            'frozen_basis': bool(args.space == 'calcium'),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(f'closure audit: {args.output}')
    print('history variance gain (nats):',
          result['history_variance_probe']['gain_nats_per_transition'])
    for k, m in result['lags'].items():
        print('lag', k, 'semigroup rel err',
              m['semigroup_operator_relative_error'],
              'cov rel err', m['covariance_relative_error'])


if __name__ == '__main__':
    main()
