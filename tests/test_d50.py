import math
import unittest

from global_d50.d50 import D50Error, calculate_d50


class CalculateD50Tests(unittest.TestCase):
    def test_interpolates_in_log2_diameter(self) -> None:
        result = calculate_d50([0.5, 1.0], [40.0, 60.0])
        self.assertAlmostEqual(result.d50_mm, math.sqrt(0.5), places=12)
        self.assertEqual(result.method, "interpolated")

    def test_result_is_independent_of_input_order_and_plateau(self) -> None:
        ascending = calculate_d50([0.25, 0.5, 1.0], [1.4, 1.4, 87.3])
        descending = calculate_d50([1.0, 0.5, 0.25], [87.3, 1.4, 1.4])
        self.assertAlmostEqual(ascending.d50_mm, descending.d50_mm, places=12)
        self.assertEqual(ascending.lower_diameter_mm, 0.5)

    def test_upper_plateau_uses_smallest_tied_diameter(self) -> None:
        result = calculate_d50(
            [0.25, 0.5, 1.0, 2.0],
            [10.0, 60.0, 60.0, 90.0],
        )
        self.assertEqual(result.upper_diameter_mm, 0.5)
        self.assertEqual(result.upper_percent, 60.0)
        self.assertAlmostEqual(result.d50_mm, 0.25 * 2**0.8, places=12)

    def test_exact_50_plateau_follows_usgs_largest_lower_diameter_rule(self) -> None:
        result = calculate_d50([0.25, 0.5, 1.0], [40.0, 50.0, 50.0])
        self.assertEqual(result.d50_mm, 1.0)
        self.assertEqual(result.method, "exact_plateau")

    def test_single_exact_target_returns_that_diameter(self) -> None:
        result = calculate_d50([0.25, 0.5, 1.0], [40.0, 50.0, 60.0])
        self.assertEqual(result.d50_mm, 0.5)
        self.assertEqual(result.lower_diameter_mm, 0.5)
        self.assertEqual(result.upper_diameter_mm, 0.5)
        self.assertEqual(result.method, "exact")

    def test_legacy_lower_extrapolation_is_explicit(self) -> None:
        result = calculate_d50(
            [0.063, 0.125],
            [60.0, 90.0],
            allow_legacy_extrapolation=True,
        )
        self.assertLess(result.d50_mm, 0.063)
        self.assertEqual(result.method, "extrapolated_lower")

    def test_legacy_upper_extrapolation_is_explicit(self) -> None:
        result = calculate_d50(
            [0.063, 0.125],
            [10.0, 40.0],
            allow_legacy_extrapolation=True,
        )
        self.assertGreater(result.d50_mm, 0.125)
        self.assertEqual(result.upper_diameter_mm, 2**8)
        self.assertEqual(result.upper_percent, 100.0)
        self.assertEqual(result.method, "extrapolated_upper")

    def test_duplicate_diameter_is_rejected(self) -> None:
        with self.assertRaises(D50Error):
            calculate_d50([0.25, 0.5, 0.5], [20.0, 40.0, 60.0])

    def test_invalid_target_is_rejected(self) -> None:
        for target in (-1.0, 101.0, math.inf, math.nan):
            with self.subTest(target=target), self.assertRaises(D50Error):
                calculate_d50([0.25, 0.5], [40.0, 60.0], target_percent=target)

    def test_legacy_extrapolation_rejects_non_d50_target(self) -> None:
        with self.assertRaises(D50Error):
            calculate_d50(
                [0.25, 0.5],
                [40.0, 60.0],
                target_percent=25.0,
                allow_legacy_extrapolation=True,
            )

    def test_nonmonotonic_distribution_is_rejected(self) -> None:
        with self.assertRaises(D50Error):
            calculate_d50([0.25, 0.5, 1.0], [40.0, 30.0, 60.0])


if __name__ == "__main__":
    unittest.main()
