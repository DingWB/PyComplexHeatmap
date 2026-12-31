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

    def test_onco_print_row_groups_of_different_sizes(self):
        # s2 is altered in g0, s1 in g1 and g2, s0 in g2 only.
        altered = {("g0", "s2"), ("g1", "s1"), ("g2", "s1"), ("g2", "s0")}
        data = pd.DataFrame(
            [
                (f"g{i}", f"s{j}", int((f"g{i}", f"s{j}") in altered), 0)
                for i in range(3)
                for j in range(3)
            ],
            columns=["Gene", "Sample", "AMP", "MUT"],
        )
        plotter = oncoPrintPlotter(
            data=data,
            x="Sample",
            y="Gene",
            values=["AMP", "MUT"],
            colors=["red", "blue"],
            row_split=pd.Series(
                ["A", "B", "B"], index=["g0", "g1", "g2"], name="Group"
            ),
            row_cluster=False,
        )

        self.assertEqual(plotter.row_order, [["g0"], ["g1", "g2"]])
        self.assertEqual(plotter.col_order, [["s2", "s1", "s0"]])

    def test_onco_print_orders_samples_with_many_rows(self):
        # All samples share the first gene and differ only in the last two.
        genes = [f"g{i:02d}" for i in range(64)]
        altered = {
            "s0": {"g00"},
            "s1": {"g00", "g63"},
            "s2": {"g00", "g62"},
            "s3": {"g00", "g62", "g63"},
        }
        data = pd.DataFrame(
            [(g, s, int(g in altered[s]), 0) for g in genes for s in altered],
            columns=["Gene", "Sample", "AMP", "MUT"],
        )
        plotter = oncoPrintPlotter(
            data=data,
            x="Sample",
            y="Gene",
            values=["AMP", "MUT"],
            colors=["red", "blue"],
            row_cluster=False,
            remove_empty_rows=False,
        )

        self.assertEqual(plotter.col_order, [["s3", "s2", "s1", "s0"]])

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
