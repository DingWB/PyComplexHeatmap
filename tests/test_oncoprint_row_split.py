import matplotlib

matplotlib.use("Agg")

import pandas as pd

from PyComplexHeatmap import oncoPrintPlotter


def test_row_split_with_groups_of_different_sizes():
    df = pd.DataFrame(
        [
            (f"g{i}", f"s{j}", int((i + j) % 3 == 0), int((i * j) % 4 == 1))
            for i in range(5)
            for j in range(8)
        ],
        columns=["Gene", "Sample", "AMP", "MUT"],
    )
    groups = pd.Series(
        ["A", "A", "B", "B", "B"], index=[f"g{i}" for i in range(5)], name="group"
    )

    op = oncoPrintPlotter(
        data=df,
        x="Sample",
        y="Gene",
        values=["AMP", "MUT"],
        colors=["red", "blue"],
        row_split=groups,
    )

    assert sorted(map(len, op.row_order)) == [2, 3]
    assert sorted(op.col_order[0]) == [f"s{j}" for j in range(8)]
