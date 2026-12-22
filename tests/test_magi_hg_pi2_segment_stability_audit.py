"""Synthetic unit tests; the archived result JSON is never opened."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from experiments.magi_hg_round import pi2_segment_stability_audit as audit


def _fixed_cell(fish_index: int, horizon_index: int) -> dict:
    base = 0.10 + 0.01 * fish_index + 0.001 * horizon_index
    spans = {
        model: [base + 0.001 * model_index + 0.0001 * span
                for span in range(audit.SPAN_COUNT)]
        for model_index, model in enumerate(audit.MODELS)
    }
    risk = {model: sum(values) / audit.SPAN_COUNT for model, values in spans.items()}
    contrasts = {}
    for contrast_index, contrast in enumerate(audit.CONTRASTS):
        delta = (risk['y8'] - risk['plus_x']) if contrast == 'increment' else 0.001 * contrast_index
        contrasts[contrast] = {
            'delta': delta,
            'gain_percent': 100.0 * delta / risk['y8'],
            'leave_one_out_delta': [delta - 0.0001 * (block + 1)
                                    for block in range(audit.SPAN_COUNT)],
        }
    return {
        'risk': risk,
        'contrasts': contrasts,
        'origin_loss_sha256': {model: f'{model_index:064x}'
                               for model_index, model in enumerate(audit.MODELS)},
        'span_mse': spans,
    }


def fixed_payload() -> dict:
    return {
        'schema': audit.FIXED_Y_SCHEMA,
        'blind_6': False,
        'nl3_executed': False,
        'promotion': 'none',
        'fish': [{
            'fish': fish,
            'horizons': {horizon: _fixed_cell(fish_index, horizon_index)
                         for horizon_index, horizon in enumerate(audit.HORIZONS)},
        } for fish_index, fish in enumerate(audit.FISH)],
    }


def _gate_cell(ratios, weight=None, gain=0.0, leave_out=(0.0, 0.0, 0.0, 0.0),
               vs_unit=0.01) -> dict:
    if weight is None:
        weight = min(max(min(ratios), 0.0), 1.0)
    return {
        'ratios': list(ratios),
        'weight': weight,
        'risk': 0.1,
        'spans': [0.1, 0.1, 0.1, 0.1],
        'loss_sha256': 'a' * 64,
        'gain_percent': gain,
        'vs_unit': vs_unit,
        'leave_out': list(leave_out),
    }


def gate_spec() -> dict:
    return {
        audit.FISH[0]: {
            '1': _gate_cell([0.9, 0.5, 0.2], gain=1.0, leave_out=[0.1, 0.2, 0.3, 0.4]),
            '4': _gate_cell([0.4, -0.2, -0.1]),
            '16': _gate_cell([0.3, -0.5, -0.2]),
            '55': _gate_cell([-0.1, -0.2, -0.05]),
            '180': _gate_cell([-0.3, -0.2, -0.05]),
        },
        audit.FISH[1]: {
            '1': _gate_cell([0.2, 0.1, -0.1]),
            '4': _gate_cell([0.5, 0.25, 0.1], gain=-0.5,
                            leave_out=[-0.4, -0.3, -0.2, -0.1]),
            '16': _gate_cell([-0.02, -0.05, -0.03]),
            '55': _gate_cell([0.06, -0.0004, -0.03]),
            '180': _gate_cell([-0.1, -0.16, -0.14]),
        },
    }


def gate_payload() -> dict:
    fish = []
    for name in audit.FISH:
        horizons = gate_spec()[name]
        fish.append({'fish': name, 'horizons': horizons})
    fallback_count = sum(cell['weight'] == 0.0
                         for entry in fish for cell in entry['horizons'].values())
    return {
        'promotion': 'none',
        'replay_exact': True,
        'passed': False,
        'fallback_count': fallback_count,
        'fish': fish,
    }


@pytest.mark.parametrize('values, expected', [
    ([1.0, 2.0, 3.0], 'all_positive'),
    ([-1.0, -2.0], 'all_negative'),
    ([0.0, 0.0], 'all_zero'),
    ([1.0, -1.0, 0.0], 'mixed_sign'),
    ([1.0, 0.0], 'positive_with_zero'),
    ([-1.0, 0.0], 'negative_with_zero'),
])
def test_sign_pattern_extraction(values, expected):
    assert audit.sign_pattern(values) == expected


def test_sign_flip_requires_both_signs():
    assert audit.has_sign_flip([1.0, -1.0, 0.0]) is True
    assert audit.has_sign_flip([1.0, 0.0]) is False
    assert audit.has_sign_flip([0.0, 0.0]) is False


def test_increment_span_gaps_are_per_score_span():
    cell = _fixed_cell(0, 0)
    cell['span_mse']['y8'] = [0.50, 0.40, 0.30, 0.20]
    cell['span_mse']['plus_x'] = [0.60, 0.35, 0.30, 0.10]
    cell['contrasts']['increment']['leave_one_out_delta'] = [-1.0, 2.0, 0.0, -3.0]
    derived = audit.derive_fixed_cell(cell)
    assert derived['unit_increment_span_gaps'] == pytest.approx(
        [-0.10, 0.05, 0.0, 0.10])
    assert derived['unit_increment_min_gap'] == pytest.approx(-0.10)
    assert derived['unit_increment_min_gap_score_span'] == 0
    assert derived['unit_increment_max_gap'] == pytest.approx(0.10)
    assert derived['unit_increment_max_gap_score_span'] == 3
    assert derived['unit_increment_gap_sign_pattern'] == 'mixed_sign'
    assert derived['unit_increment_gap_sign_flip'] is True
    assert derived['unit_increment_all_span_gaps_negative'] is False
    assert derived['leave_one_out_sign_pattern'] == 'mixed_sign'
    assert derived['leave_one_out_sign_flip'] is True
    assert derived['leave_one_out_sign_stable'] is False


def test_increment_leave_one_out_sign_stability():
    cell = _fixed_cell(0, 0)
    cell['contrasts']['increment']['leave_one_out_delta'] = [-0.1, -0.2, -0.3, -0.4]
    derived = audit.derive_fixed_cell(cell)
    assert derived['leave_one_out_sign_pattern'] == 'all_negative'
    assert derived['leave_one_out_all_negative'] is True
    assert derived['leave_one_out_sign_stable'] is True


@pytest.mark.parametrize('ratios, strictly, weakly, decay', [
    ([0.9, 0.5, 0.2], True, True, True),
    ([0.9, 0.9, 0.2], False, True, False),
    ([0.9, 0.5, 0.6], False, False, False),
    ([0.9, 0.5, -0.2], True, True, False),
])
def test_monotone_decay_detection(ratios, strictly, weakly, decay):
    derived = audit.derive_gate_cell(_gate_cell(ratios))
    assert derived['ratio_strictly_decreasing'] is strictly
    assert derived['ratio_weakly_decreasing'] is weakly
    assert derived['all_positive_monotone_decay'] is decay


def test_weight_is_clipped_minimum_and_fallback_is_zero():
    positive = audit.derive_gate_cell(_gate_cell([0.8, 0.3, 0.5], weight=0.3))
    assert positive['weight_equals_clipped_min'] is True
    assert positive['fallback'] is False
    assert positive['min_ratio'] == pytest.approx(0.3)

    fallback = audit.derive_gate_cell(_gate_cell([0.8, -0.1, 0.5], weight=0.0))
    assert fallback['weight_equals_clipped_min'] is True
    assert fallback['fallback'] is True

    clipped = audit.derive_gate_cell(_gate_cell([1.2, 1.5, 1.1], weight=1.0))
    assert clipped['clipped_min_ratio'] == 1.0
    assert clipped['weight_equals_clipped_min'] is True

    tampered = audit.derive_gate_cell(_gate_cell([0.8, 0.3, 0.5], weight=0.2))
    assert tampered['weight_equals_clipped_min'] is False
    assert tampered['weight_min_abs_error'] == pytest.approx(0.1)
    assert tampered['fallback'] is False


@pytest.mark.parametrize('weight, gain, leave_out, expected', [
    (0.0, 1.0, [1.0, 2.0, 3.0, 4.0], 'fallback_no_transfer'),
    (0.2, 0.5, [0.1, 0.2, 0.3, 0.4], 'positive_gain_all_spans_positive'),
    (0.2, 0.5, [0.1, -0.2, 0.3, 0.4], 'positive_gain_partial_spans'),
    (0.2, -0.5, [-0.1, -0.2, -0.3, -0.4], 'negative_gain_all_spans_negative'),
    (0.2, -0.5, [-0.1, 0.2, -0.3, -0.4], 'negative_gain_partial_spans'),
    (0.2, 0.0, [0.1, 0.2, 0.3, 0.4], 'zero_gain'),
])
def test_transfer_classification(weight, gain, leave_out, expected):
    assert audit.classify_transfer(weight, gain, leave_out) == expected
    derived = audit.derive_gate_cell(
        _gate_cell([0.5, 0.4, 0.3], weight=weight, gain=gain, leave_out=leave_out))
    assert derived['transfer'] == expected


def test_summary_counts_from_synthetic_cells():
    spec = gate_spec()
    cells = [{'fish': fish, 'horizon': horizon,
              **audit.derive_gate_cell(spec[fish][horizon])}
             for fish in audit.FISH for horizon in audit.HORIZONS]
    summary = audit.summarize_gate_cells(cells, archived_fallback=8,
                                         archived_passed=False)
    assert summary['fallback_count'] == 8
    assert summary['fallback_denominator'] == 10
    assert summary['fallback_count_consistent'] is True
    assert summary['ratio_sign_flip_count'] == 4
    assert summary['ratio_sign_flip_cells'] == [
        f'{audit.FISH[0]}/h4', f'{audit.FISH[0]}/h16',
        f'{audit.FISH[1]}/h1', f'{audit.FISH[1]}/h55']
    assert summary['all_positive_monotone_decay_count'] == 2
    assert summary['all_positive_monotone_decay_cells'] == [
        f'{audit.FISH[0]}/h1', f'{audit.FISH[1]}/h4']
    assert summary['positive_weight_count'] == 2
    assert summary['positive_weight_negative_score_gain_count'] == 1
    assert summary['positive_weight_negative_score_gain_cells'] == [
        f'{audit.FISH[1]}/h4']
    assert summary['primary_horizon']['recomputed_passed'] is False
    assert summary['primary_horizon']['archived_passed'] is False
    assert summary['primary_horizon']['consistent'] is True
    assert summary['primary_horizon']['status'] == 'failed'
    detail = {cell['fish']: cell for cell in summary['primary_horizon']['cells']}
    assert detail[audit.FISH[0]]['fallback'] is True
    assert detail[audit.FISH[1]]['transfer'] == 'negative_gain_all_spans_negative'


def _bad_schema(payload):
    payload['schema'] = 'wrong'


def _bad_fish_order(payload):
    payload['fish'].reverse()


def _missing_horizon(payload):
    del payload['fish'][0]['horizons']['16']


def _short_leave_one_out(payload):
    payload['fish'][0]['horizons']['1']['contrasts']['increment'][
        'leave_one_out_delta'].pop()


def _short_span(payload):
    payload['fish'][0]['horizons']['1']['span_mse']['y8'].pop()


def _blind6(payload):
    payload['blind_6'] = True


@pytest.mark.parametrize('mutation, message', [
    (_bad_schema, 'schema mismatch'),
    (_bad_fish_order, 'fish keys mismatch'),
    (_missing_horizon, 'horizons mismatch'),
    (_short_leave_one_out, 'leave_one_out_delta'),
    (_short_span, 'span_mse.y8'),
    (_blind6, 'Blind-6'),
])
def test_fixed_y_schema_mismatches_are_rejected(mutation, message):
    payload = deepcopy(fixed_payload())
    mutation(payload)
    with pytest.raises(ValueError, match=message):
        audit.validate_fixed_y(payload)


def _gate_promotion(payload):
    payload['promotion'] = 'promote'


def _gate_short_ratios(payload):
    payload['fish'][0]['horizons']['1']['ratios'].pop()


def _gate_short_spans(payload):
    payload['fish'][0]['horizons']['1']['spans'].pop()


def _gate_missing_horizon(payload):
    del payload['fish'][1]['horizons']['180']


def _gate_weight_out_of_range(payload):
    payload['fish'][0]['horizons']['1']['weight'] = 1.5


@pytest.mark.parametrize('mutation, message', [
    (_gate_promotion, 'promotion must be none'),
    (_gate_short_ratios, 'ratios must be a list of 3'),
    (_gate_short_spans, 'spans must be a list of 4'),
    (_gate_missing_horizon, 'horizons mismatch'),
    (_gate_weight_out_of_range, 'outside'),
])
def test_gate_schema_mismatches_are_rejected(mutation, message):
    payload = deepcopy(gate_payload())
    mutation(payload)
    with pytest.raises(ValueError, match=message):
        audit.validate_gate(payload)


def test_pinned_loader_rejects_hash_drift(tmp_path):
    payload = gate_payload()
    raw = (json.dumps(payload, sort_keys=True) + '\n').encode()
    path = tmp_path / 'gate.json'
    path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    loaded, receipt = audit.load_pinned_json(path, digest, 'synthetic gate')
    assert loaded == payload
    assert receipt == {'sha256': digest, 'bytes': len(raw)}
    with pytest.raises(ValueError, match='sha256 mismatch'):
        audit.load_pinned_json(path, '0' * 64, 'synthetic gate')
