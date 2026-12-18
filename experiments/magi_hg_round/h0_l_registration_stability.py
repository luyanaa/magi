"""Frozen causal registration-stability diagnostic for the MSC H0-L cohort.

This module is diagnostic-only. It opens only fit-window frames [4,24), never
reads the signal suffix, never scores prediction, and cannot amend H0-L.
"""
from __future__ import annotations

from hashlib import file_digest, sha256
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import SimpleITK as sitk

from . import h0_t_msc_intake as intake
from . import launch_contract as contract
from .h0_hcptrt_raw_operator import Template, fingerprint, foreground, grid_to_fixed, itk_image, physical_centroid, Index

PIN = {'path': 'results/magi_hg/h0_l_registration_stability_v1_protocol.json',
       'sha256': 'c15dd11b94b0ba81fd58b32986aaec3c99805390f140bad65a7468d2ea201537'}
need = intake._need
AuditError = intake.nifti.AuditError

WINDOW = (4, 24)
SEED_NAMES = ('centroid_zero', 'principal_d0', 'principal_d1', 'principal_d2', 'principal_d3')


def deletion_sets(indices):
    """Empty reference plus exactly one singleton deletion for every fit index."""
    return [frozenset()] + [frozenset((i,)) for i in indices]


def deletion_label(deletion):
    return 'full' if not deletion else f'omit_{next(iter(deletion))}'


def _pose_arrays(transform):
    matrix = np.asarray(transform.GetMatrix(), dtype=np.float64).reshape(3, 3)
    center = np.asarray(transform.GetCenter(), dtype=np.float64)
    translation = np.asarray(transform.GetParameters()[3:], dtype=np.float64)
    offset = translation + center - matrix @ center
    return matrix, center, translation, offset


def apply_transform(transform, points):
    """Vectorized LPS physical rigid mapping, matching sitk.Euler3DTransform."""
    matrix, _, _, offset = _pose_arrays(transform)
    return np.asarray(points, dtype=np.float64) @ matrix.T + offset


def physical_points(mask, affine):
    """Physical centers of foreground voxels in ITK/LPS coordinates, matching Euler transforms."""
    indices = np.argwhere(mask)
    homogeneous = np.concatenate((indices.astype(np.float64), np.ones((len(indices), 1))), axis=1)
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(affine, dtype=np.float64)
    return homogeneous @ lps[:3].T


def transform_displacement(first, second, points):
    if len(points) == 0:
        return 0.0
    return float(np.linalg.norm(apply_transform(first, points) - apply_transform(second, points), axis=1).max())


def mask_moments(mask, image):
    idx = np.argwhere(mask > 0).astype(np.float64)
    need(len(idx) > 0, 'Empty mask moments')
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    points = (idx * spacing) @ direction.T + origin
    center = points.mean(axis=0)
    delta = points - center
    cov = delta.T @ delta / len(points)
    eigvals, eigvecs = np.linalg.eigh(cov)
    need(np.isfinite(eigvecs).all() and np.all(eigvals > 0), 'Degenerate mask principal axes')
    return center, eigvals, eigvecs


def principal_rotations(fixed_mask, fixed_image, moving_mask, moving_image):
    """The four proper principal-axis rotations Q=V_m D V_f^T in deterministic order."""
    _, _, vf = mask_moments(fixed_mask, fixed_image)
    _, _, vm = mask_moments(moving_mask, moving_image)
    rotations = []
    for bits in range(8):
        signs = [1.0 if bits & (1 << axis) else -1.0 for axis in range(3)]
        matrix = vm @ np.diag(signs) @ vf.T
        if np.linalg.det(matrix) > 0.0:
            rotations.append(matrix)
    need(len(rotations) == 4, 'Expected exactly four proper principal-axis seeds')
    return rotations


def seed_transforms(ref, mask, affine, standard):
    """Production centroid seed followed by the four frozen principal-axis seeds."""
    fixed = itk_image(ref, affine)
    centroid = physical_centroid(mask, fixed)
    translate = standard.centroid - centroid
    base = sitk.Euler3DTransform()
    base.SetCenter(tuple(centroid))
    base.SetTranslation(tuple(translate))
    moving_mask = sitk.GetArrayFromImage(standard.mask).transpose(2, 1, 0) > 0
    rotations = principal_rotations(mask, fixed, moving_mask, standard.mask)
    out = [base]
    for matrix in rotations:
        pose = sitk.Euler3DTransform()
        pose.SetCenter(tuple(centroid))
        pose.SetMatrix(tuple(float(v) for v in matrix.ravel()))
        pose.SetTranslation(tuple(translate))
        out.append(pose)
    return fixed, centroid, translate, out


def _fit_once(ref, mask, affine, standard, reg_cfg, out_cfg, initial):
    """Exact inherited registration body with only the initial rigid pose injected."""
    fixed = itk_image(ref, affine)
    centroid = physical_centroid(mask, fixed)
    translate = standard.centroid - centroid
    seed_pose = sitk.Euler3DTransform(initial)
    reg = sitk.ImageRegistrationMethod()
    reg.SetNumberOfWorkUnits(1)
    reg.SetMetricAsMattesMutualInformation(reg_cfg["mattes_bins"])
    reg.SetMetricFixedMask(itk_image(mask.astype(np.uint8), affine))
    reg.SetMetricMovingMask(standard.mask)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(reg_cfg["sampling_fraction"], reg_cfg["seed"])
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel(reg_cfg["shrink_factors"])
    reg.SetSmoothingSigmasPerLevel(reg_cfg["smoothing_sigmas_mm"])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetOptimizerAsRegularStepGradientDescent(reg_cfg["step_mm"], reg_cfg["min_step_mm"], reg_cfg["iterations_per_level"])
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(seed_pose, inPlace=True)
    try:
        reg.Execute(fixed, standard.t2)
    except RuntimeError:
        raise AuditError("Pinned rigid optimizer could not register the calibration reference") from None
    params = np.asarray(seed_pose.GetParameters())
    need(np.isfinite(params).all(), "Rigid optimizer returned a nonfinite transform")
    atlas_on_grid = grid_to_fixed(standard.labels, fixed, seed_pose)
    warped_mask = grid_to_fixed(standard.mask, fixed, seed_pose) > 0
    denom = int(mask.sum()) + int(warped_mask.sum())
    dice = 2 * int((mask & warped_mask).sum()) / denom
    atlas_readout = Index.from_grid(np.where(mask, atlas_on_grid, 0), out_cfg["atlas_count"], out_cfg)
    angles = float(np.abs(params[:3]).max())
    shift = float(np.linalg.norm(params[3:] - translate))
    good = (dice >= reg_cfg["dice_min"] and angles <= reg_cfg["angle_abs_max_rad"]
            and shift <= reg_cfg["max_translation_delta_mm"] and np.all(atlas_readout.sizes >= atlas_readout.minimum))
    info = {"coarse_gate_pass": bool(good), "mask_dice": dice, "supported_labels": int((atlas_readout.sizes >= atlas_readout.minimum).sum()),
            "min_support_voxels": int(atlas_readout.sizes.min()), "angle_max_abs_rad": angles,
            "translation_delta_from_centroid_mm": shift,
            "metric": float(reg.GetMetricValue()),
            "projection_fingerprint": fingerprint(atlas_readout.offsets, atlas_readout.ids, atlas_readout.sizes)}
    return seed_pose, params, info


def atlas_integrity(info, minimum):
    return bool(info['supported_labels'] == 100 and info['min_support_voxels'] >= minimum)


def select_seed(outcomes, tolerance):
    """Minimum metric within frozen tolerance, then frozen seed order."""
    best = 0
    best_metric = float(outcomes[0]['info']['metric'])
    for index in range(1, len(outcomes)):
        metric = float(outcomes[index]['info']['metric'])
        if metric < best_metric - tolerance:
            best = index
            best_metric = metric
    return best


def fit_reference(ref, mask, affine, standard, reg_cfg, out_cfg, tie_tolerance):
    fixed, centroid, translate, seeds = seed_transforms(ref, mask, affine, standard)
    outcomes = []
    for name, seed in zip(SEED_NAMES, seeds, strict=True):
        pose, params, info = _fit_once(ref, mask, affine, standard, reg_cfg, out_cfg, seed)
        outcomes.append({'seed': name, 'pose': pose, 'params': params, 'info': info})
    best = select_seed(outcomes, tie_tolerance)
    return {'outcomes': outcomes, 'best': best, 'mask': mask, 'affine': affine}


def seed_consensus(fit, points, metric_gap, displacement_mm):
    """R1 competing-minimum diagnostic on the same reference and point set."""
    outcomes = fit['outcomes']
    best = outcomes[fit['best']]
    competitors = []
    for i, other in enumerate(outcomes):
        if i == fit['best']:
            continue
        gap = other['info']['metric'] - best['info']['metric']
        distance = transform_displacement(best['pose'], other['pose'], points)
        row = {'seed': other['seed'], 'metric_gap': gap, 'displacement_mm': distance,
               'competing': bool(gap <= metric_gap and distance > displacement_mm)}
        competitors.append(row)
    return {'pass': not any(row['competing'] for row in competitors), 'competitors': competitors}


def compressed_mask(mask):
    packed = np.packbits(np.asarray(mask, dtype=np.uint8).ravel(order='C'))
    return {'shape': [int(x) for x in mask.shape], 'encoding': 'packbits-corder-zlib-base64',
            'data': base64.b64encode(zlib.compress(packed.tobytes(), level=9)).decode('ascii')}


def serializable_fit(fit, minimum):
    rows = []
    for outcome in fit['outcomes']:
        info = outcome['info']
        matrix, center, translation, offset = _pose_arrays(outcome['pose'])
        rows.append({'seed': outcome['seed'],
                     'params': [float(x) for x in outcome['params']],
                     'pose': {'matrix': [[float(x) for x in row] for row in matrix],
                              'center': [float(x) for x in center],
                              'translation': [float(x) for x in translation],
                              'offset': [float(x) for x in offset]},
                     'info': {k: (bool(info[k]) if k == 'coarse_gate_pass' else
                                  int(info[k]) if k in ('supported_labels', 'min_support_voxels') else
                                  float(info[k]) if k != 'projection_fingerprint' else str(info[k]))
                              for k in ('coarse_gate_pass', 'mask_dice', 'supported_labels', 'min_support_voxels',
                                        'angle_max_abs_rad', 'translation_delta_from_centroid_mm', 'metric',
                                        'projection_fingerprint')},
                     'atlas_integrity': bool(atlas_integrity(info, minimum))})
    return {'seeds': rows, 'best_index': int(fit['best']), 'best_seed': fit['outcomes'][fit['best']]['seed'],
            'foreground_mask': compressed_mask(fit['mask'])}



def stability_summary(variants, affine, material_mm, metric_gap, minimum):
    """Frozen deletion and initialization classification for one run and rule family."""
    full = variants[frozenset()]
    full_points = physical_points(full['mask'], affine)
    consensus = seed_consensus(full, full_points, metric_gap, material_mm)
    rows = {}
    max_shift = 0.0
    flips = []
    base = full['outcomes'][full['best']]
    base_integrity = atlas_integrity(base['info'], minimum)
    for deletion, fit in sorted(variants.items(), key=lambda item: (len(item[0]), next(iter(item[0]), -1))):
        selected = fit['outcomes'][fit['best']]
        integrity = atlas_integrity(selected['info'], minimum)
        row = {'label': deletion_label(deletion), 'integrity': bool(integrity),
               'supported_labels': int(selected['info']['supported_labels']),
               'min_support_voxels': int(selected['info']['min_support_voxels']),
               'coarse_gate_pass': bool(selected['info']['coarse_gate_pass']),
               'metric': float(selected['info']['metric'])}
        if deletion:
            union_points = physical_points(full['mask'] | fit['mask'], affine)
            shift = transform_displacement(base['pose'], selected['pose'], union_points)
            row['displacement_mm'] = shift
            max_shift = max(max_shift, shift)
            if integrity != base_integrity:
                flips.append(deletion_label(deletion))
        rows[deletion_label(deletion)] = row
    any_integrity = any(row['integrity'] for row in rows.values())
    if flips or not consensus['pass']:
        classification = 'unstable'
    elif not any_integrity:
        classification = 'stable_fail'
    elif base_integrity and all(row['integrity'] for row in rows.values()):
        classification = 'stable_pass'
    else:
        # No variant reaches integrity despite a passing full reference cannot occur;
        # a mixed non-flipping pattern is still not evidence of a usable stable rule.
        classification = 'stable_fail'
    zero_full = full['outcomes'][0]
    zero_rows = {}
    zero_integrity = atlas_integrity(zero_full['info'], minimum)
    zero_max_shift = 0.0
    zero_flips = []
    for deletion, fit in sorted(variants.items(), key=lambda item: (len(item[0]), next(iter(item[0]), -1))):
        selected = fit['outcomes'][0]
        integrity = atlas_integrity(selected['info'], minimum)
        row = {'integrity': bool(integrity), 'supported_labels': int(selected['info']['supported_labels']),
               'min_support_voxels': int(selected['info']['min_support_voxels']),
               'coarse_gate_pass': bool(selected['info']['coarse_gate_pass']), 'metric': float(selected['info']['metric'])}
        if deletion:
            union_points = physical_points(full['mask'] | fit['mask'], affine)
            shift = transform_displacement(zero_full['pose'], selected['pose'], union_points)
            row['displacement_mm'] = shift
            zero_max_shift = max(zero_max_shift, shift)
            if integrity != zero_integrity:
                zero_flips.append(deletion_label(deletion))
        zero_rows[deletion_label(deletion)] = row
    zero_class = 'unstable' if zero_flips else ('stable_pass' if all(r['integrity'] for r in zero_rows.values()) else 'stable_fail')
    seed_counts = {name: sum(1 for fit in variants.values() if fit['outcomes'][fit['best']]['seed'] == name)
                   for name in SEED_NAMES}
    return {'r1': {'classification': classification, 'seed_consensus_pass': consensus['pass'],
                   'competitors': consensus['competitors'], 'deletion_flips': flips,
                   'max_deletion_displacement_mm': max_shift, 'variants': rows,
                   'best_seed_counts': seed_counts},
            'r0': {'classification': zero_class, 'deletion_flips': zero_flips,
                   'max_deletion_displacement_mm': zero_max_shift, 'variants': zero_rows,
                   'full_vs_r1_displacement_mm': float(transform_displacement(zero_full['pose'], base['pose'], full_points)),
                   'full_vs_r1_metric_gap': float(full['outcomes'][full['best']]['info']['metric'] - zero_full['info']['metric'])}}


def reference_stack(frame_at, indices, deletion, shape):
    """Voxelwise temporal median over exactly the finite causal fit-window volumes."""
    stack = []
    for index in indices:
        need(WINDOW[0] <= index < WINDOW[1], 'Registration stability read outside the causal fit window')
        if index in deletion:
            continue
        frame = np.asarray(frame_at(index), dtype=np.float32)
        need(frame.shape == tuple(shape), 'Fit-window frame shape mismatch')
        need(np.isfinite(frame).all(), 'Nonfinite causal fit-window volume')
        stack.append(frame)
    need(len(stack) == len(indices) - len(deletion), 'Causal reference count mismatch')
    return np.median(np.stack(stack, axis=-1), axis=-1).astype(np.float32)


def analyze_frames(frame_at, indices, shape, affine, standard, reg_cfg, out_cfg, stability_cfg):
    variants = {}
    for deletion in deletion_sets(indices):
        ref = reference_stack(frame_at, indices, deletion, shape)
        mask = foreground(ref, reg_cfg)
        variants[deletion] = fit_reference(ref, mask, affine, standard, reg_cfg, out_cfg,
                                           stability_cfg['seed_tie_tolerance'])
    measurements = {deletion_label(deletion): serializable_fit(fit, out_cfg['min_voxels_per_group'])
                    for deletion, fit in variants.items()}
    summary = stability_summary(variants, affine, stability_cfg['material_displacement_mm'],
                                stability_cfg['seed_metric_gap'], out_cfg['min_voxels_per_group'])
    summary['measurements'] = measurements
    summary['affine'] = [[float(x) for x in row] for row in np.asarray(affine, dtype=np.float64)]
    return summary


def frozen_configs(protocol):
    op = protocol['shared_operator']
    reg_cfg = {k: op[k] for k in ('mask_q_percentile', 'mask_rel_threshold', 'mask_min_voxels', 'sampling_fraction', 'seed',
                                  'mattes_bins', 'shrink_factors', 'smoothing_sigmas_mm', 'step_mm', 'min_step_mm',
                                  'iterations_per_level', 'dice_min', 'angle_abs_max_rad', 'max_translation_delta_mm')}
    out_cfg = {k: op[k] for k in ('atlas_count', 'min_voxels_per_group', 'min_valid_voxel_fraction')}
    return reg_cfg, out_cfg, protocol['stability']


class BoundSource(intake.Source):
    def __init__(self, cfg, inventory, archive):
        super().__init__(cfg)
        self.pins = {r['path']: r for r in inventory['ledger'] if r['method'] == 'HEAD'}
        self.allowed = set(self.pins)
        self.historical = {v['source']['url']: v['source']['sha256'] for v in archive['stage0']['candidates']}
        need(len(self.allowed) == 20 and len(self.historical) == 2, 'Wrong cohort size')

    def _connection(self, url, mode):
        if mode == 'GET':
            head = self.ledger[-1]
            pin = self.pins[url.removeprefix(self.root)]
            need(head['url'] == url and all(head[k] == pin[k] for k in ('etag', 'version_id', 'object_bytes')),
                 'Version changed before GET')
        return super()._connection(url, mode)

    def fetch_msc(self, relative, dest, cap):
        record = super().fetch_msc(relative, dest, cap)
        self.allowed.remove(relative)
        with dest.open('rb') as f:
            md5 = file_digest(f, 'md5').hexdigest()
        need(md5 == self.pins[relative]['etag'].strip('"'), 'Annex digest mismatch')
        if '/ses-func01/' in relative:
            need(record['sha256'] == self.historical[record['url']], 'H0-T digest mismatch')
        record['md5'] = md5
        return record


def validate_scope(protocol, partial):
    scope = protocol['scope']
    expected = {(r['subject'], r['session']) for r in partial['runs']}
    need(len(partial['runs']) == scope['run_count'] and len(expected) == scope['run_count'], 'Parent cohort mismatch')
    need({r['subject'] for r in partial['runs']} == set(scope['subjects']), 'Parent subject scope mismatch')
    need(sorted(r['session'] for r in partial['runs'] if r['subject'] == scope['subjects'][0]) == scope['sessions']
         and sorted(r['session'] for r in partial['runs'] if r['subject'] == scope['subjects'][1]) == scope['sessions'],
         'Parent session scope mismatch')


def cohort_decision(rows):
    r0classes = [r['stability']['r0']['classification'] for r in rows]
    r1classes = [r['stability']['r1']['classification'] for r in rows]
    return {'r0_estimator_sensitive': any(v == 'unstable' for v in r0classes),
            'r0_stable_failure': not any(v == 'unstable' for v in r0classes) and any(v == 'stable_fail' for v in r0classes),
            'r1_causal_candidate_validated': bool(rows) and all(v == 'stable_pass' for v in r1classes),
            'r1_any_unstable': any(v == 'unstable' for v in r1classes),
            'counts': {'r0': {k: r0classes.count(k) for k in ('stable_pass', 'stable_fail', 'unstable')},
                       'r1': {k: r1classes.count(k) for k in ('stable_pass', 'stable_fail', 'unstable')}},
            'veto': 'partial-order stage-0 veto remains; this diagnostic cannot score or amend H0-L'}


def pinned_bytes(pin):
    raw = (contract.ROOT / pin['path']).read_bytes()
    if sha256(raw).hexdigest() != pin['sha256']:
        raise ValueError(f"Input differs from the frozen launch: {pin['path']}")
    return raw


def pinned_input(pin):
    """Frozen local JSON input read; one immediate retry covers transient cloud-sync reads."""
    try:
        return contract.pinned_json(pin)
    except json.JSONDecodeError:
        return contract.pinned_json(pin)


def main():
    protocol = pinned_input(PIN)
    parents = protocol['parents']
    pinned_bytes(parents['design'])
    for key in ('partial_order_protocol', 'partial_order_results', 'inventory', 'h0_t_protocol', 'h0_t_results', 'raw_prefix_protocol'):
        pinned_input(parents[key])
    partial = pinned_input(parents['partial_order_results'])
    inventory = pinned_input(parents['inventory'])
    cfg = pinned_input(parents['h0_t_protocol'])
    archive = pinned_input(parents['h0_t_results'])
    parent = pinned_input(parents['raw_prefix_protocol'])
    validate_scope(protocol, partial)
    cfg['transport'].update(max_gets=protocol['transport']['max_gets'], max_total_bytes=protocol['transport']['max_total_bytes'])
    reg_cfg, out_cfg, stability_cfg = frozen_configs(protocol)
    indices = list(range(*protocol['causal_window']['fit_window_half_open']))
    need(indices == protocol['causal_window']['fit_indices_zero_based'], 'Frozen causal indices mismatch')
    source = BoundSource(cfg, inventory, archive)
    result = {'schema': 'magi_hg.h0_l_r.registration_stability.result.v1', 'protocol': PIN,
              'scored': False, 'promotion': 'none', 'diagnostic_only': True, 'original_axis': 'HOLD',
              'passed': False, 'runs': [], 'receipts': source.ledger,
              'source_sha256': {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                for m in (intake, intake.raw, intake.raw_audit, intake.nifti, intake.prior, contract)},
              'driver_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    with (contract.ROOT / protocol['result']).open('x') as output:
        try:
            with TemporaryDirectory() as tmp:
                standard = intake.raw_audit.fetch_templates(source, parent['templates'], Path(tmp))
                for path in sorted(source.pins):
                    subject, session = path.split('/')[:2]
                    row = {'subject': subject, 'session': session, 'status': 'incomplete'}
                    result['runs'].append(row)
                    cfg['sources']['msc']['bold_pattern'] = path
                    with TemporaryDirectory(dir=tmp) as work:
                        work = Path(work)
                        compressed = work / 'bold.nii.gz'
                        dest = work / 'bold.nii'
                        row['source'] = source.fetch_msc(path, compressed, cfg['transport']['max_raw_gzip_bytes_each'])
                        image = intake.nifti.unpack_volume_series(compressed, dest, cfg['transport']['max_uncompressed_run_bytes'])
                        compressed.unlink()
                        clock = intake._header(image, cfg)
                        row['volume_clock'] = clock
                        shape = tuple(int(v) for v in clock['shape'][:3])
                        affine = intake.nifti._affine(image)
                        proxy = image.dataobj
                        frame_at = lambda i: np.asarray(proxy[..., int(i)], dtype=np.float32)
                        row['stability'] = analyze_frames(frame_at, indices, shape, affine, standard,
                                                          reg_cfg, out_cfg, stability_cfg)
                        dest.unlink()
                        row['status'] = 'complete'
                    print(subject, session, row['status'], flush=True)
            result['decision'] = cohort_decision(result['runs'])
            result['passed'] = not source.allowed and all(r['status'] == 'complete' for r in result['runs'])
        except intake.prior.INPUT_ERRORS as exc:
            result['failure'] = {'kind': type(exc).__name__, 'issue': str(exc)}
        finally:
            result.update(requests=source.gets, bytes=source.bytes)
            json.dump(result, output, indent=2, allow_nan=False)
            print(file=output)
    print('H0-L-R complete:', result['passed'], result.get('failure'), result.get('decision'))


if __name__ == '__main__':
    main()
