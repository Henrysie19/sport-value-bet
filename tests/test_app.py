import pandas as pd

import app


def test_unscored_row_is_white():
    row = pd.Series(
        {
            "Resultado real": "",
            "Resultado estimado": "Gana local",
            "Marcador real": "",
            "Marcador predicho": "1-0",
        }
    )

    styles = app._highlight_result_rows(row)

    assert set(styles) == {"background-color: #ffffff"}


def test_scored_row_keeps_result_colors():
    row = pd.Series(
        {
            "Resultado real": "Gana local",
            "Resultado estimado": "Gana local",
            "Marcador real": "1-0",
            "Marcador predicho": "1-0",
        }
    )

    styles = app._highlight_result_rows(row)

    assert set(styles) == {"background-color: #82d28b"}
