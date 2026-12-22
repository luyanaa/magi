"""Archive-only audit of PI2 correction stability across validation and score segments.

Reads only the two pinned PI2 development JSON results. It never opens raw data,
the Blind-6 cache, HDF5 inputs, or reruns any experiment.
"""
from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = 'results/magi_hg/pi2_segment_stability_audit_v1.json'
AUDIT_SCHEMA = 'magi_hg.pi2_correction_segment_stability.audit.v1'
FIXED_Y_SCHEMA = 'magi_hg.pi2_fixed_y.zebrafish_dev.result.v1'

FISH = ('5112020_f0_ok', '5112020_f1_ok')
HORIZONS = ('1', '4', '16', '55', '180')
MODELS = ('ar', 'persistence', 'local_mean', 'y8', 'plus_x', 'plus_past', 'plus_y')
CONTRASTS = ('increment', 'timing', 'capacity', 'vs_ar', 'vs_local', 'vs_persistence')
SPAN_COUNT = 4
VALIDATION_BLOCK_COUNT = 3
CELL_COUNT = len(FISH) * len(HORIZONS)

INPUTS = {
    'fixed_y': {
        'path': 'results/magi_hg/pi2_fixed_y_dev_v1_results.json',
        'sha256': 'e3930448cac0638c1f5ebab9bacf982107b544627a8b09ce5b67697f8334e815',
    },
    'gate': {
        'path': 'results/magi_hg/pi2_gate_dev_v1_results.json',
        'sha256': '9db4e3aea1a35255ca34a08f124e05e22c925e48e5996f4c3fd6eee4adfac08c',
    },
}

DERIVATION_RULES = {
    'inputs_only': 'Only the two pinned archived JSON results are read; no raw data, cache, HDF5, Blind-6, or rerun.',
    'validation_blocks': 'gate ratios[3] are slopes on three chronological validation blocks.',
    'score_spans': 'span_mse[model][4] and gate spans[4] are means over four separate consecutive score spans; ratios and spans must not be index-aligned.',
    'unit_increment_span_gaps': 'unit_increment_span_gaps[i] = span_mse.y8[i] - span_mse.plus_x[i] for score span i.',
    'unit_increment_contrast': 'contrasts.increment.delta equals risk.y8 - risk.plus_x in the fixed-Y archive; its sign means the unit X increment improves loss only if positive.',
    'unit_increment_leave_one_out': 'leave-one-out values are contrasts.increment.leave_one_out_delta[4] as archived; only their signs are classified.',
    'gate_weight': 'weight = clip(min(ratios), 0, 1); fallback := weight == 0.0.',
    'ratio_sign_pattern': 'mixed_sign requires at least one positive and one negative ratio; sign_flip uses that same condition.',
    'monotone_decay': 'all_positive_monotone_decay := all ratios > 0 and ratios[0] > ratios[1] > ratios[2].',
    'transfer': 'For weight > 0: positive_gain_all_spans_positive requires gain_percent > 0 and all four leave_out > 0; negative_gain_all_spans_negative requires gain_percent < 0 and all four leave_out < 0; otherwise partial or zero.',
    'promotion': 'none. diagnostic_only=true. No promotion, leaderboard, or NL3 execution.',
}

UNCERTAINTY = [
    'Only 2 fish x 5 horizons are archived; no broader cohort inference is possible.',
    'The archive exposes 3 validation-block ratios and 4 score-span means, not per-origin or per-channel values; within-segment distributions cannot be audited.',
    'Validation ratios and score spans are different partitions and are never aligned index-wise.',
    'The fixed-Y unit increment and the gate correction use different fitted objects; sign agreement is evidence, not equality of magnitudes.',
    'Blind-6 is untouched and no promotion claim is made.',
]


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(value: object, label: str) -> float:
    _need(isinstance(value, (int, float)) and not isinstance(value, bool),
          f'{label} must be a number')
    value = float(value)
    _need(math.isfinite(value), f'{label} must be finite')
    return value


def _numbers(values: object, length: int, label: str) -> list[float]:
    _need(isinstance(values, list) and len(values) == length,
          f'{label} must be a list of {length} numbers')
    return [_finite(value, f'{label}[{i}]') for i, value in enumerate(values)]


def _sha256_hex(value: object, label: str) -> str:
    _need(isinstance(value, str) and len(value) == 64, f'{label} must be a sha256 hex string')
    _need(all(character in '0123456789abcdef' for character in value),
          f'{label} must be lowercase hexadecimal')
    return value


def validate_fixed_y(payload: dict) -> None:
    _need(isinstance(payload, dict), 'fixed-Y payload must be an object')
    _need(payload.get('schema') == FIXED_Y_SCHEMA, 'fixed-Y schema mismatch')
    _need(payload.get('promotion') == 'none', 'fixed-Y promotion must be none')
    _need(payload.get('blind_6') is False, 'fixed-Y archive must not contain Blind-6')
    _need(payload.get('nl3_executed') is False, 'fixed-Y archive must not have run NL3')
    fish = payload.get('fish')
    _need(isinstance(fish, list) and len(fish) == len(FISH), 'fixed-Y fish count mismatch')
    _need(tuple(entry.get('fish') for entry in fish) == FISH, 'fixed-Y fish keys mismatch')
    for entry in fish:
        name = entry['fish']
        horizons = entry.get('horizons')
        _need(isinstance(horizons, dict) and set(horizons) == set(HORIZONS),
              f'fixed-Y horizons mismatch for {name}')
        for horizon in HORIZONS:
            cell = horizons[horizon]
            label = f'fixed-Y {name} h={horizon}'
            _need(isinstance(cell, dict), f'{label} must be an object')
            required = {'risk', 'contrasts', 'origin_loss_sha256', 'span_mse'}
            _need(required <= set(cell), f'{label} missing fields')
            risk = cell['risk']
            _need(isinstance(risk, dict) and set(risk) == set(MODELS),
                  f'{label} risk keys mismatch')
            for model in MODELS:
                _finite(risk[model], f'{label} risk.{model}')
            contrasts = cell['contrasts']
            _need(isinstance(contrasts, dict) and set(contrasts) == set(CONTRASTS),
                  f'{label} contrast keys mismatch')
            for contrast in CONTRASTS:
                item = contrasts[contrast]
                _need(isinstance(item, dict), f'{label} contrast {contrast} must be an object')
                _finite(item.get('delta'), f'{label} contrast {contrast} delta')
                _finite(item.get('gain_percent'), f'{label} contrast {contrast} gain_percent')
                _numbers(item.get('leave_one_out_delta'), SPAN_COUNT,
                         f'{label} contrast {contrast} leave_one_out_delta')
            hashes = cell['origin_loss_sha256']
            _need(isinstance(hashes, dict) and set(hashes) == set(MODELS),
                  f'{label} origin_loss_sha256 keys mismatch')
            for model in MODELS:
                _sha256_hex(hashes[model], f'{label} origin_loss_sha256.{model}')
            spans = cell['span_mse']
            _need(isinstance(spans, dict) and set(spans) == set(MODELS),
                  f'{label} span_mse keys mismatch')
            for model in MODELS:
                _numbers(spans[model], SPAN_COUNT, f'{label} span_mse.{model}')


def validate_gate(payload: dict) -> None:
    _need(isinstance(payload, dict), 'gate payload must be an object')
    _need(payload.get('promotion') == 'none', 'gate promotion must be none')
    _need(payload.get('replay_exact') is True, 'gate archive must replay exactly')
    _need(isinstance(payload.get('passed'), bool), 'gate passed must be boolean')
    fallback_count = payload.get('fallback_count')
    _need(isinstance(fallback_count, int) and not isinstance(fallback_count, bool),
          'gate fallback_count must be an integer')
    _need(0 <= fallback_count <= CELL_COUNT, 'gate fallback_count out of range')
    fish = payload.get('fish')
    _need(isinstance(fish, list) and len(fish) == len(FISH), 'gate fish count mismatch')
    _need(tuple(entry.get('fish') for entry in fish) == FISH, 'gate fish keys mismatch')
    for entry in fish:
        name = entry['fish']
        horizons = entry.get('horizons')
        _need(isinstance(horizons, dict) and set(horizons) == set(HORIZONS),
              f'gate horizons mismatch for {name}')
        for horizon in HORIZONS:
            cell = horizons[horizon]
            label = f'gate {name} h={horizon}'
            _need(isinstance(cell, dict), f'{label} must be an object')
            required = {'ratios', 'weight', 'risk', 'spans', 'loss_sha256',
                        'gain_percent', 'vs_unit', 'leave_out'}
            _need(required <= set(cell), f'{label} missing fields')
            _numbers(cell['ratios'], VALIDATION_BLOCK_COUNT, f'{label} ratios')
            weight = _finite(cell['weight'], f'{label} weight')
            _need(0.0 <= weight <= 1.0, f'{label} weight outside [0,1]')
            _finite(cell['risk'], f'{label} risk')
            _numbers(cell['spans'], SPAN_COUNT, f'{label} spans')
            _sha256_hex(cell['loss_sha256'], f'{label} loss_sha256')
            _finite(cell['gain_percent'], f'{label} gain_percent')
            _finite(cell['vs_unit'], f'{label} vs_unit')
            _numbers(cell['leave_out'], SPAN_COUNT, f'{label} leave_out')


def load_pinned_json(path: Path | str, expected_sha256: str,
                     label: str = 'input') -> tuple[dict, dict]:
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    _need(digest == expected_sha256,
          f'{label} sha256 mismatch: expected {expected_sha256}, got {digest}')
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f'{label} is not valid JSON: {error}') from error
    return payload, {'sha256': digest, 'bytes': len(raw)}


def load_inputs(root: Path | str = ROOT) -> tuple[dict, dict]:
    payloads, receipts = {}, {}
    for name, pin in INPUTS.items():
        payload, receipt = load_pinned_json(Path(root) / pin['path'], pin['sha256'], name)
        receipt['path'] = pin['path']
        payloads[name] = payload
        receipts[name] = receipt
    validate_fixed_y(payloads['fixed_y'])
    validate_gate(payloads['gate'])
    return payloads, receipts


def sign_of(value: float) -> int:
    value = _finite(value, 'sign input')
    return 1 if value > 0 else -1 if value < 0 else 0


def sign_label(value: float) -> str:
    return {1: 'positive', -1: 'negative', 0: 'zero'}[sign_of(value)]


def sign_pattern(values: list[float]) -> str:
    _need(bool(values), 'sign pattern requires values')
    signs = [sign_of(value) for value in values]
    has_positive, has_negative, has_zero = 1 in signs, -1 in signs, 0 in signs
    if has_positive and has_negative:
        return 'mixed_sign'
    if has_positive:
        return 'positive_with_zero' if has_zero else 'all_positive'
    if has_negative:
        return 'negative_with_zero' if has_zero else 'all_negative'
    return 'all_zero'


def has_sign_flip(values: list[float]) -> bool:
    signs = {sign_of(value) for value in values}
    return 1 in signs and -1 in signs


def _cell_id(fish: str, horizon: str) -> str:
    return f'{fish}/h{horizon}'


def derive_fixed_cell(cell: dict) -> dict:
    y8 = _numbers(cell['span_mse']['y8'], SPAN_COUNT, 'span_mse.y8')
    plus_x = _numbers(cell['span_mse']['plus_x'], SPAN_COUNT, 'span_mse.plus_x')
    gaps = [left - right for left, right in zip(y8, plus_x, strict=True)]
    increment = cell['contrasts']['increment']
    leave_one_out = _numbers(increment['leave_one_out_delta'], SPAN_COUNT,
                             'increment.leave_one_out_delta')
    minimum, maximum = min(gaps), max(gaps)
    signs = {sign_of(value) for value in leave_one_out}
    return {
        'unit_increment_span_gaps': gaps,
        'unit_increment_gap_sign_pattern': sign_pattern(gaps),
        'unit_increment_gap_sign_flip': has_sign_flip(gaps),
        'unit_increment_all_span_gaps_negative': all(value < 0 for value in gaps),
        'unit_increment_min_gap': minimum,
        'unit_increment_min_gap_score_span': gaps.index(minimum),
        'unit_increment_max_gap': maximum,
        'unit_increment_max_gap_score_span': gaps.index(maximum),
        'contrast_delta': _finite(increment['delta'], 'increment.delta'),
        'contrast_gain_percent': _finite(increment['gain_percent'],
                                         'increment.gain_percent'),
        'leave_one_out_delta': leave_one_out,
        'leave_one_out_sign_pattern': sign_pattern(leave_one_out),
        'leave_one_out_sign_flip': has_sign_flip(leave_one_out),
        'leave_one_out_all_negative': all(value < 0 for value in leave_one_out),
        'leave_one_out_all_positive': all(value > 0 for value in leave_one_out),
        'leave_one_out_sign_stable': len(signs) == 1,
    }


def classify_transfer(weight: float, gain_percent: float,
                      leave_out: list[float]) -> str:
    if weight == 0.0:
        return 'fallback_no_transfer'
    if gain_percent > 0:
        if all(value > 0 for value in leave_out):
            return 'positive_gain_all_spans_positive'
        return 'positive_gain_partial_spans'
    if gain_percent < 0:
        if all(value < 0 for value in leave_out):
            return 'negative_gain_all_spans_negative'
        return 'negative_gain_partial_spans'
    return 'zero_gain'


def derive_gate_cell(cell: dict) -> dict:
    ratios = _numbers(cell['ratios'], VALIDATION_BLOCK_COUNT, 'ratios')
    weight = _finite(cell['weight'], 'weight')
    _need(0.0 <= weight <= 1.0, 'weight outside [0,1]')
    gain_percent = _finite(cell['gain_percent'], 'gain_percent')
    leave_out = _numbers(cell['leave_out'], SPAN_COUNT, 'leave_out')
    vs_unit = _finite(cell['vs_unit'], 'vs_unit')
    clipped_min = min(max(min(ratios), 0.0), 1.0)
    strictly_decreasing = all(left > right for left, right in
                              zip(ratios, ratios[1:]))
    weakly_decreasing = all(left >= right for left, right in
                            zip(ratios, ratios[1:]))
    fallback = weight == 0.0
    return {
        'ratios': ratios,
        'ratio_sign_pattern': sign_pattern(ratios),
        'ratio_sign_flip': has_sign_flip(ratios),
        'ratio_all_positive': all(value > 0 for value in ratios),
        'ratio_strictly_decreasing': strictly_decreasing,
        'ratio_weakly_decreasing': weakly_decreasing,
        'all_positive_monotone_decay': (all(value > 0 for value in ratios)
                                        and strictly_decreasing),
        'min_ratio': min(ratios),
        'clipped_min_ratio': clipped_min,
        'weight': weight,
        'weight_equals_clipped_min': math.isclose(weight, clipped_min,
                                                  rel_tol=0.0, abs_tol=1e-15),
        'weight_min_abs_error': abs(weight - clipped_min),
        'fallback': fallback,
        'risk': _finite(cell['risk'], 'risk'),
        'gain_percent': gain_percent,
        'gain_sign': sign_label(gain_percent),
        'leave_out': leave_out,
        'leave_out_sign_pattern': sign_pattern(leave_out),
        'leave_out_sign_flip': has_sign_flip(leave_out),
        'leave_out_all_positive': all(value > 0 for value in leave_out),
        'leave_out_all_negative': all(value < 0 for value in leave_out),
        'min_leave_out': min(leave_out),
        'vs_unit': vs_unit,
        'vs_unit_positive': vs_unit > 0,
        'positive_weight': weight > 0.0,
        'positive_weight_negative_score_gain': weight > 0.0 and gain_percent < 0,
        'transfer': classify_transfer(weight, gain_percent, leave_out),
    }


def derive_cells(fixed_y: dict, gate: dict) -> tuple[list[dict], list[dict]]:
    fixed_index = {entry['fish']: entry['horizons'] for entry in fixed_y['fish']}
    gate_index = {entry['fish']: entry['horizons'] for entry in gate['fish']}
    fixed_cells, gate_cells = [], []
    for fish in FISH:
        for horizon in HORIZONS:
            fixed_cells.append({'fish': fish, 'horizon': horizon,
                                **derive_fixed_cell(fixed_index[fish][horizon])})
            gate_cells.append({'fish': fish, 'horizon': horizon,
                               **derive_gate_cell(gate_index[fish][horizon])})
    return fixed_cells, gate_cells


def summarize_fixed_cells(cells: list[dict]) -> dict:
    patterns: dict[str, int] = {}
    for cell in cells:
        pattern = cell['unit_increment_gap_sign_pattern']
        patterns[pattern] = patterns.get(pattern, 0) + 1
    return {
        'cell_count': len(cells),
        'unit_increment_gap_count': sum(len(cell['unit_increment_span_gaps'])
                                        for cell in cells),
        'unit_increment_gap_negative_count': sum(
            sum(value < 0 for value in cell['unit_increment_span_gaps'])
            for cell in cells),
        'unit_increment_all_span_gaps_negative_cell_count': sum(
            cell['unit_increment_all_span_gaps_negative'] for cell in cells),
        'unit_increment_gap_sign_pattern_counts': patterns,
        'unit_increment_leave_one_out_negative_count': sum(
            sum(value < 0 for value in cell['leave_one_out_delta']) for cell in cells),
        'unit_increment_all_leave_one_out_negative_cell_count': sum(
            cell['leave_one_out_all_negative'] for cell in cells),
        'unit_increment_negative_delta_cell_count': sum(
            cell['contrast_delta'] < 0 for cell in cells),
        'unit_increment_all_leave_one_out_sign_stable_cell_count': sum(
            cell['leave_one_out_sign_stable'] for cell in cells),
    }


def summarize_gate_cells(cells: list[dict], archived_fallback: int | None = None,
                         archived_passed: bool | None = None) -> dict:
    fallback_count = sum(cell['fallback'] for cell in cells)
    sign_flips = [cell for cell in cells if cell['ratio_sign_flip']]
    decays = [cell for cell in cells if cell['all_positive_monotone_decay']]
    positive = [cell for cell in cells if cell['positive_weight']]
    negative_gain = [cell for cell in positive
                     if cell['positive_weight_negative_score_gain']]
    primary = [cell for cell in cells if cell['horizon'] == '4']
    primary_passed = (len(primary) == len(FISH)
                      and all(cell['min_leave_out'] > 0 and cell['vs_unit'] > 0
                              for cell in primary))
    primary_consistent = None if archived_passed is None else archived_passed == primary_passed
    fallback_consistent = None if archived_fallback is None else archived_fallback == fallback_count
    return {
        'cell_count': len(cells),
        'fallback_count': fallback_count,
        'fallback_denominator': len(cells),
        'archived_fallback_count': archived_fallback,
        'fallback_count_consistent': fallback_consistent,
        'ratio_sign_flip_count': len(sign_flips),
        'ratio_sign_flip_cells': [_cell_id(cell['fish'], cell['horizon'])
                                  for cell in sign_flips],
        'all_positive_monotone_decay_count': len(decays),
        'all_positive_monotone_decay_cells': [_cell_id(cell['fish'], cell['horizon'])
                                              for cell in decays],
        'positive_weight_count': len(positive),
        'positive_weight_cells': [_cell_id(cell['fish'], cell['horizon'])
                                  for cell in positive],
        'positive_weight_negative_score_gain_count': len(negative_gain),
        'positive_weight_negative_score_gain_cells': [
            _cell_id(cell['fish'], cell['horizon']) for cell in negative_gain],
        'positive_weight_positive_score_gain_count': sum(
            cell['gain_percent'] > 0 for cell in positive),
        'positive_weight_zero_score_gain_count': sum(
            cell['gain_percent'] == 0 for cell in positive),
        'primary_horizon': {
            'horizon': '4',
            'archived_passed': archived_passed,
            'recomputed_passed': primary_passed,
            'consistent': primary_consistent,
            'status': 'passed' if primary_passed else 'failed',
            'cells': [{
                'fish': cell['fish'],
                'weight': cell['weight'],
                'fallback': cell['fallback'],
                'gain_percent': cell['gain_percent'],
                'gain_sign': cell['gain_sign'],
                'leave_out': cell['leave_out'],
                'leave_out_sign_pattern': cell['leave_out_sign_pattern'],
                'min_leave_out': cell['min_leave_out'],
                'vs_unit': cell['vs_unit'],
                'vs_unit_positive': cell['vs_unit_positive'],
                'transfer': cell['transfer'],
                'passes_primary_rule': (cell['min_leave_out'] > 0
                                        and cell['vs_unit'] > 0),
            } for cell in primary],
        },
    }


def build_audit(root: Path | str = ROOT) -> dict:
    payloads, receipts = load_inputs(root)
    fixed_cells, gate_cells = derive_cells(payloads['fixed_y'], payloads['gate'])
    fixed_summary = summarize_fixed_cells(fixed_cells)
    gate_summary = summarize_gate_cells(
        gate_cells,
        archived_fallback=payloads['gate']['fallback_count'],
        archived_passed=payloads['gate']['passed'],
    )
    _need(gate_summary['fallback_count_consistent'],
          'archived gate fallback_count disagrees with derived cells')
    _need(gate_summary['primary_horizon']['consistent'],
          'archived gate passed disagrees with derived primary horizon')
    summary = {
        'cells_total': CELL_COUNT,
        'fish': list(FISH),
        'horizons': list(HORIZONS),
        'fallback_count': gate_summary['fallback_count'],
        'fallback_denominator': gate_summary['fallback_denominator'],
        'archived_fallback_count': gate_summary['archived_fallback_count'],
        'fallback_count_consistent': gate_summary['fallback_count_consistent'],
        'ratio_sign_flip_count': gate_summary['ratio_sign_flip_count'],
        'ratio_sign_flip_cells': gate_summary['ratio_sign_flip_cells'],
        'all_positive_monotone_decay_count': gate_summary['all_positive_monotone_decay_count'],
        'all_positive_monotone_decay_cells': gate_summary['all_positive_monotone_decay_cells'],
        'positive_weight_count': gate_summary['positive_weight_count'],
        'positive_weight_negative_score_gain_count': (
            gate_summary['positive_weight_negative_score_gain_count']),
        'positive_weight_negative_score_gain_cells': (
            gate_summary['positive_weight_negative_score_gain_cells']),
        'positive_weight_positive_score_gain_count': (
            gate_summary['positive_weight_positive_score_gain_count']),
        'unit_increment_gap_negative_count': fixed_summary['unit_increment_gap_negative_count'],
        'unit_increment_gap_denominator': fixed_summary['unit_increment_gap_count'],
        'unit_increment_all_span_gaps_negative_cell_count': (
            fixed_summary['unit_increment_all_span_gaps_negative_cell_count']),
        'unit_increment_leave_one_out_negative_count': (
            fixed_summary['unit_increment_leave_one_out_negative_count']),
        'unit_increment_all_leave_one_out_negative_cell_count': (
            fixed_summary['unit_increment_all_leave_one_out_negative_cell_count']),
        'primary_horizon': gate_summary['primary_horizon'],
    }
    return {
        'schema': AUDIT_SCHEMA,
        'promotion': 'none',
        'diagnostic_only': True,
        'generated_by': 'experiments/magi_hg_round/pi2_segment_stability_audit.py',
        'inputs': {
            'fixed_y': {
                **receipts['fixed_y'],
                'schema': payloads['fixed_y']['schema'],
                'fish': list(FISH),
                'horizons': list(HORIZONS),
            },
            'gate': {
                **receipts['gate'],
                'fish': list(FISH),
                'horizons': list(HORIZONS),
                'replay_exact': payloads['gate']['replay_exact'],
            },
        },
        'derivation_rules': DERIVATION_RULES,
        'fixed_y': {'cells': fixed_cells, 'summary': fixed_summary},
        'gate': {'cells': gate_cells, 'summary': gate_summary},
        'summary': summary,
        'uncertainty': UNCERTAINTY,
    }


def dumps_audit(audit: dict) -> str:
    return json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + '\n'


def write_audit(audit: dict, path: Path | str) -> Path:
    path = Path(path)
    path.write_text(dumps_audit(audit), encoding='utf-8')
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT,
                        help='repository root containing results/magi_hg')
    parser.add_argument('--out', type=Path, default=None,
                        help=f'output path (default: ROOT/{OUTPUT})')
    args = parser.parse_args(argv)
    audit = build_audit(args.root)
    out = args.out if args.out is not None else args.root / OUTPUT
    write_audit(audit, out)
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
