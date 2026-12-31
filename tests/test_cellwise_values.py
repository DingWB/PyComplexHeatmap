import unittest
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PyComplexHeatmap import (
    ClusterMapPlotter,
    DotClustermapPlotter,
    HeatmapAnnotation,
    anno_label,
    anno_simple,
    oncoPrintPlotter,
)
from PyComplexHeatmap.clustermap import DendrogramPlotter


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

    def test_dot_sizes_accept_nullable_dtype(self):
        data = pd.DataFrame(
            [(f"g{i}", f"s{j}", 1.0 * i, i + j) for i in range(3) for j in range(4)],
            columns=["Gene", "Sample", "Value", "Size"],
        ).astype({"Size": "Int64"})
        plotter = DotClustermapPlotter(
            data=data, x="Sample", y="Gene", value="Value", s="Size"
        )

        self.assertTrue((plotter.kwargs["s"].dtypes == float).all())

    def test_dots_with_the_same_size_are_drawn(self):
        for size in (5, 0):
            with self.subTest(size=size):
                data = pd.DataFrame(
                    [(f"g{i}", f"s{j}", i + j, size) for i in range(3) for j in range(4)],
                    columns=["Gene", "Sample", "Value", "Size"],
                )
                plotter = DotClustermapPlotter(
                    data=data, x="Sample", y="Gene", value="Value", s="Size"
                )

                dots = plotter.heatmap_axes[0, 0].collections[0]
                np.testing.assert_allclose(dots.get_sizes(), plotter.max_s)
                markers = plotter.legend_dict["Size (dot)"][0][0]
                self.assertEqual([float(label) for label in markers], [size])

    def test_split_group_with_one_member(self):
        # g3 and s4 are far away from the others and form their own groups.
        data = pd.DataFrame(
            np.random.default_rng(0).random((4, 5)),
            index=[f"g{i}" for i in range(4)],
            columns=[f"s{j}" for j in range(5)],
        )
        data.loc["g3"] += 100
        data["s4"] += 1000
        with mock.patch.object(
            DendrogramPlotter, "_calculate_linkage_fastcluster", side_effect=ImportError
        ):
            plotter = ClusterMapPlotter(
                data=data,
                row_split=2,
                col_split=2,
                row_cluster_metric="euclidean",
                col_cluster_metric="euclidean",
                row_dendrogram=True,
                col_dendrogram=True,
            )

        self.assertIn(["g3"], plotter.row_order)
        self.assertIn(["s4"], plotter.col_order)

    def test_annotations_accept_string_dtype(self):
        samples = [f"s{j}" for j in range(4)]
        # Strings have this dtype by default since pandas 3.
        group = pd.Series(["A", "A", "B", None], index=samples, dtype="string")
        data = pd.DataFrame(np.arange(8).reshape(2, 4) % 3, columns=samples)
        annotations = {
            "df": lambda: HeatmapAnnotation(df=group.to_frame("Group"), axis=1),
            "anno": lambda: HeatmapAnnotation(
                Group=anno_simple(group), Label=anno_label(group), axis=1
            ),
        }
        for name, annotation in annotations.items():
            with self.subTest(name):
                plotter = ClusterMapPlotter(
                    data=data, top_annotation=annotation(), col_cluster=False
                )

                colors = plotter.top_annotation.annotations[0].color_dict
                self.assertEqual(set(colors), {"A", "B"})


if __name__ == "__main__":
    unittest.main()
