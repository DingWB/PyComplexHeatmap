import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from PyComplexHeatmap import DotClustermapPlotter, oncoPrintPlotter


class CellwiseValuesTest(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_onco_print_fills_missing_cells(self):
        data = pd.DataFrame(
            {
                "Gene": ["g1", "g1", "g2", "g3", "g3"],
                "Sample": ["s1", "s2", "s1", "s2", "s3"],
                "AMP": [1, 0, 1, 0, 1],
                "MUT": [0, 1, 1, 1, 0],
            }
        )
        plotter = oncoPrintPlotter(
            data=data,
            x="Sample",
            y="Gene",
            values=["AMP", "MUT"],
            colors=["red", "blue"],
        )

        self.assertEqual(plotter.data2d.loc["g1", "s1"], [1, 0])
        self.assertEqual(plotter.data2d.loc["g2", "s3"], [0, 0])

    def test_onco_print_splits_rows_and_cols(self):
        # Genes g0-g2 are altered in samples s0-s3, genes g3-g5 in the others.
        data = pd.DataFrame(
            [
                (f"g{i}", f"s{j}", int((i < 3) == (j < 4)), 0)
                for i in range(6)
                for j in range(8)
            ],
            columns=["Gene", "Sample", "AMP", "MUT"],
        )
        plotter = oncoPrintPlotter(
            data=data,
            x="Sample",
            y="Gene",
            values=["AMP", "MUT"],
            colors=["red", "blue"],
            row_split=2,
            col_split=2,
        )

        self.assertEqual(
            sorted(sorted(rows) for rows in plotter.row_order),
            [["g0", "g1", "g2"], ["g3", "g4", "g5"]],
        )
        self.assertEqual(
            sorted(sorted(cols) for cols in plotter.col_order),
            [["s0", "s1", "s2", "s3"], ["s4", "s5", "s6", "s7"]],
        )

    def test_dot_sizes_are_scaled_to_unit_range(self):
        data = pd.DataFrame(
            [(f"g{i}", f"s{j}", 1.0 * i, 2.0 + i + 3 * j) for i in range(3) for j in range(4)],
            columns=["Gene", "Sample", "Value", "Size"],
        )
        plotter = DotClustermapPlotter(
            data=data, x="Sample", y="Gene", value="Value", c="Value", s="Size"
        )

        sizes = plotter.kwargs["s"]
        self.assertAlmostEqual(sizes.loc["g0", "s0"], 0)
        self.assertAlmostEqual(sizes.loc["g2", "s3"], 1)
        self.assertAlmostEqual(sizes.loc["g1", "s0"], 1 / 11)


if __name__ == "__main__":
    unittest.main()
