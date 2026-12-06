"""Behavioral tests for the explicit real-signal access gate."""

import unittest

from experiments.toyoshima_state_sufficiency.audit.independent_adapter import (
    PreExtractionError,
    load_signal_arrays,
)


class SignalLoadGateTests(unittest.TestCase):
    def test_signal_arrays_are_rejected_without_explicit_reviewed_go(self):
        with self.assertRaisesRegex(PreExtractionError, "reviewed_go=True"):
            load_signal_arrays(None)


if __name__ == "__main__":
    unittest.main()
