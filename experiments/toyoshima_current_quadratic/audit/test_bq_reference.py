from fractions import Fraction
import math
import unittest

import numpy as np

from experiments.toyoshima_current_quadratic.audit import bq_reconcile as audit
from experiments.toyoshima_current_quadratic.audit import bq_reference as ref


class BQReferenceControlledTests(unittest.TestCase):
    def test_hand_constructed_full_rank_quadratic_recovers_public_beta(self):
        signs = (-1, -1, 0, 0, 1, 1)
        psi_c = (-0.75, -0.25, -0.5, 0.25, 0.5, 0.75)
        columns = ref.bq_column_names(signs)
        x = [ref.bq_design_row(sign, c, signs) for sign, c in zip(signs, psi_c)]
        beta = np.asarray((1.5, -2.0, 0.75, 3.0, -4.0), dtype=np.float64)
        y = [float(row @ beta) for row in x]
        weights = [Fraction(1, 24), Fraction(2, 24), Fraction(3, 24), Fraction(4, 24), Fraction(6, 24), Fraction(8, 24)]

        fit = ref.fit_weighted_qr(x, y, weights, columns)

        self.assertEqual(fit.status, "full_rank")
        self.assertEqual(fit.rank, len(columns))
        np.testing.assert_allclose(fit.beta, beta, rtol=1e-12, atol=1e-12)
        heldout = ref.bq_design_row(0, 0.125, signs)
        diagnostic = ref.predict_and_diagnose(fit, heldout)
        self.assertEqual(diagnostic.prediction_status, "supported")
        self.assertEqual(diagnostic.leverage_status, "supported")
        self.assertAlmostEqual(diagnostic.prediction, float(heldout @ beta), places=12)

    def test_stored_binary64_psi_is_self_multiplied_not_fraction_squared(self):
        psi = 0.1
        state = ref.restore_state({
            "status": "supported",
            "U_tilde_exact": "1/10",
            "s2_exact": "1/1",
            "sign": 1,
            "psi": psi,
        })
        row = ref.bq_design_row(state.sign, state.psi, (-1, 1))
        self.assertEqual(row[-1], float(np.float64(psi) * np.float64(psi)))
        self.assertNotEqual(row[-1], float(Fraction(1, 100)))
        bad = {"status": "supported", "U_tilde_exact": "1/10", "s2_exact": "1/1", "sign": 1, "psi": math.nextafter(psi, math.inf)}
        with self.assertRaises(ref.ReferenceError):
            ref.restore_state(bad)
        bad["psi"] = psi
        bad["sign"] = -1
        with self.assertRaises(ref.ReferenceError):
            ref.restore_state(bad)
        bad["sign"] = 1.0
        with self.assertRaises(ref.ReferenceError):
            ref.restore_state(bad)

    def test_full_rank_bh_does_not_rescue_rank_three_bq(self):
        c = (-0.25, -0.25, 0.25, 0.5)
        h = (0.0, 0.25, 0.0, 0.0)
        signs = (-1, -1, 1, 1)
        d_minus = [float(value == -1) for value in signs]
        d_plus = [float(value == 1) for value in signs]
        b1 = np.asarray([[d_minus[i], d_plus[i], c[i]] for i in range(4)], dtype=np.float64)
        bh = np.asarray([[d_minus[i], d_plus[i], c[i], h[i]] for i in range(4)], dtype=np.float64)
        self.assertEqual(np.linalg.matrix_rank(b1), 3)
        self.assertEqual(np.linalg.matrix_rank(bh), 4)

        columns = ref.bq_column_names(signs)
        bq = [ref.bq_design_row(signs[i], c[i], signs) for i in range(4)]
        fit = ref.fit_weighted_qr(bq, (0.0, 1.0, -1.0, 2.0), [Fraction(1, 4)] * 4, columns)

        self.assertEqual(fit.status, "rank_deficient")
        self.assertEqual(fit.rank, 3)
        self.assertIsNone(fit.beta)
        self.assertEqual(audit._fold_status(True, ("full_rank",) * 3, fit.status), "source_fit_undefined")
        self.assertEqual(audit._fold_status(True, ("full_rank", "rank_deficient", "full_rank"), "full_rank"), "source_fit_undefined")
        self.assertEqual(audit._fold_status(False, ("full_rank",) * 3, "not_requested_smoke"), "not_requested_smoke")
        signs_full = (-1, -1, 0, 0, 1, 1)
        c_full = (-0.75, -0.25, -0.5, 0.25, 0.5, 0.75)
        full_columns = ref.bq_column_names(signs_full)
        full_design = [ref.bq_design_row(sign, value, signs_full) for sign, value in zip(signs_full, c_full)]
        full_fit = ref.fit_weighted_qr(full_design, (0.0,) * 6, [Fraction(1, 6)] * 6, full_columns)
        self.assertEqual(full_fit.status, "full_rank")
        self.assertEqual(audit._fold_status(True, ("full_rank",) * 3, full_fit.status), "fits_estimable")
        self.assertEqual(
            ref.common_domain(
                ("full", "rank3", "missing_prediction"),
                {"full": full_fit, "rank3": fit, "missing_prediction": full_fit},
                {"full": (0.0,), "rank3": (0.0,), "missing_prediction": ()},
            ),
            ("full",),
        )


    def test_coherent_four_animal_rank_mask_and_nested_target_loss(self):
        c_values = {
            "1": (Fraction(-1, 4), Fraction(1, 4), Fraction(1, 2)),
            "2": (Fraction(-1, 4), Fraction(-1, 4), Fraction(1, 4), Fraction(1, 2)),
            "3": (Fraction(-1, 2),),
            "4": (Fraction(-1, 4), Fraction(-1, 4), Fraction(1, 4), Fraction(1, 2)),
        }
        h_values = {
            "1": (Fraction(0),) * 3,
            "2": (Fraction(0), Fraction(1, 4), Fraction(0), Fraction(0)),
            "3": (Fraction(0),),
            "4": (Fraction(0), Fraction(1, 4), Fraction(0), Fraction(0)),
        }
        records = {
            "1": (("11", (0,)), ("12", (1, 2))),
            "2": (("21", (0, 1, 2, 3)),),
            "3": (("31", (0,)),),
            "4": (("41", (0, 1, 2, 3)),),
        }
        target_delta = (Fraction(1, 8), Fraction(1, 4), Fraction(-1, 8))
        f_values = {}
        for animal, values in c_values.items():
            f_values[animal] = tuple(
                Fraction(1, 8) * (c < 0) + Fraction(1, 4) * (c > 0)
                + Fraction(1, 2) * c - Fraction(1, 4) * c * c
                + (target_delta[index] if animal == "1" else Fraction(0))
                for index, c in enumerate(values)
            )
        position_by_slot = {
            (animal, record, anchor): index
            for animal, animal_records in records.items()
            for record, indices in animal_records
            for anchor, index in enumerate(indices)
        }

        fits = {}
        source_rows = {}
        for target in c_values:
            donors = tuple(animal for animal in c_values if animal != target)
            donor_records = {
                donor: tuple((record, len(indices)) for record, indices in records[donor])
                for donor in donors
            }
            slots = ref.nested_source_weights(donor_records)
            raw = []
            for donor, record, anchor, weight in slots:
                index = position_by_slot[(donor, record, anchor)]
                c_value = c_values[donor][index]
                raw.append((donor, record, anchor, weight, c_value, h_values[donor][index], f_values[donor][index]))
            signs = tuple(-1 if row[4] < 0 else 1 for row in raw)
            categories = ref.bq_column_names(signs)
            x = [ref.bq_design_row(sign, float(row[4]), signs) for sign, row in zip(signs, raw)]
            fit = ref.fit_weighted_qr(x, [float(row[6]) for row in raw], [row[3] for row in raw], categories)
            fits[target] = fit
            source_rows[target] = (raw, signs)

        self.assertEqual({animal: fit.rank for animal, fit in fits.items()}, {"1": 4, "2": 4, "3": 3, "4": 4})
        self.assertEqual(fits["3"].status, "rank_deficient")
        self.assertEqual(audit._fold_status(True, ("full_rank",) * 3, fits["3"].status), "source_fit_undefined")
        self.assertEqual(audit._fold_status(True, ("full_rank",) * 3, fits["1"].status), "fits_estimable")
        self.assertEqual(
            ref.common_domain(tuple(c_values), fits, {animal: ((0.0,) if fit.status == "full_rank" else ()) for animal, fit in fits.items()}),
            ("1", "2", "4"),
        )
        np.testing.assert_allclose(fits["1"].beta, (1 / 8, 1 / 4, 1 / 2, -1 / 4), rtol=1e-12, atol=1e-12)

        target_weights = {
            (record, anchor): weight
            for donor, record, anchor, weight in ref.nested_source_weights({"1": tuple((record, len(indices)) for record, indices in records["1"])})
        }
        target_predictions, target_losses = [], []
        for record, indices in records["1"]:
            for anchor, index in enumerate(indices):
                c_value = c_values["1"][index]
                sign = -1 if c_value < 0 else 1
                row = ref.bq_design_row(sign, float(c_value), (-1, 1))
                prediction = ref.predict_and_diagnose(fits["1"], row).prediction
                loss = (float(f_values["1"][index]) - prediction) ** 2
                target_predictions.append(prediction)
                target_losses.append((record, anchor, loss))
        np.testing.assert_allclose(target_predictions, (-1 / 64, 23 / 64, 7 / 16), rtol=1e-12, atol=1e-12)
        record_losses = {
            record: math.fsum(loss for name, _anchor, loss in target_losses if name == record) / len(indices)
            for record, indices in records["1"]
        }
        np.testing.assert_allclose((record_losses["11"], record_losses["12"]), (1 / 64, 5 / 128), rtol=1e-12, atol=1e-12)
        nested_loss = math.fsum(float(target_weights[(record, anchor)]) * loss for record, anchor, loss in target_losses)
        self.assertAlmostEqual(nested_loss, 7 / 256, places=15)

        raw, signs = source_rows["3"]
        weights = [row[3] for row in raw]
        b1 = [[float(sign == -1), float(sign == 1), float(row[4])] for sign, row in zip(signs, raw)]
        bh = [design_row + [float(row[5])] for design_row, row in zip(b1, raw)]
        y = [float(row[6]) for row in raw]
        self.assertEqual(ref.fit_weighted_qr(b1, y, weights, ("d_minus", "d_plus", "psi_C")).rank, 3)
        bh_fit = ref.fit_weighted_qr(bh, y, weights, ("d_minus", "d_plus", "psi_C", "psi_H"))
        self.assertEqual(bh_fit.rank, 4)

    def test_nested_source_weights_equalize_donors_then_records_then_anchors(self):
        slots = ref.nested_source_weights({
            "2": (("r3", 1),),
            "1": (("r1", 2), ("r2", 4)),
        })
        mass_by_donor = {}
        mass_by_record = {}
        for donor, record, _anchor, weight in slots:
            mass_by_donor[donor] = mass_by_donor.get(donor, Fraction(0)) + weight
            mass_by_record[(donor, record)] = mass_by_record.get((donor, record), Fraction(0)) + weight
        self.assertEqual(mass_by_donor, {"1": Fraction(1, 2), "2": Fraction(1, 2)})
        self.assertEqual(mass_by_record, {("1", "r1"): Fraction(1, 4), ("1", "r2"): Fraction(1, 4), ("2", "r3"): Fraction(1, 2)})
        self.assertEqual(sum((weight for *_rest, weight in slots), Fraction(0)), Fraction(1))

    def test_nonfinite_leverage_does_not_erase_finite_public_prediction(self):
        fit = ref.fit_weighted_qr(
            ((1.0, 0.0), (1.0, 1.0), (1.0, 2.0)),
            (0.0, 0.0, 0.0),
            (Fraction(1, 3),) * 3,
            ("a", "b"),
        )
        self.assertEqual(fit.status, "full_rank")
        diagnostic = ref.predict_and_diagnose(fit, (1e308, 0.0))
        self.assertEqual(diagnostic.prediction, 0.0)
        self.assertEqual(diagnostic.prediction_status, "supported")
        self.assertIsNone(diagnostic.leverage)
        self.assertEqual(diagnostic.leverage_status, "nonfinite_leverage")


if __name__ == "__main__":
    unittest.main()
