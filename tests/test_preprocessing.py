"""Run from the project root: python -m unittest discover -s tests."""
import unittest
import pandas as pd
from preprocessing import audit_and_clean

class QualityTests(unittest.TestCase):
    def test_quality(self):
        df = pd.DataFrame({
            "station": ["A"] * 6,
            "time": ["01.06.2025 00:15", "01.06.2025 00:45", "01.06.2025 01:15",
                     "01.06.2025 01:15", "01.06.2025 02:15", "01.06.2025 02:45"],
            "ta": [20, 29, 20, 20, None, 21],
            "lat": [49.9] * 6, "lon": [10.9] * 6,
            "lcz": ["2"] * 6, "humidity": [60] * 6,
        })
        clean, summary, _, flagged = audit_and_clean(df)
        self.assertEqual(len(clean), 4)
        self.assertEqual(summary["duplicates"], 1)
        self.assertEqual(summary["missing_temperature"], 1)
        self.assertEqual(summary["missing_intervals"], 1)
        self.assertEqual(summary["suspected_spike"], 1)
        self.assertIn(29, clean["ta"].tolist())
        self.assertEqual(len(flagged), 2)

    def test_missing_columns(self):
        with self.assertRaises(ValueError):
            audit_and_clean(pd.DataFrame({"time": []}))

if __name__ == "__main__":
    unittest.main()
