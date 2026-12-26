import pandas as pd

from agent import ui


def test_downloads_cannot_carry_spreadsheet_formulas():
    out = ui.csv(pd.DataFrame({"=name": ['=HYPERLINK("http://x","y")', "  @cmd", "plain"], "n": [-5, 0, 2]}))
    lines = out.splitlines()
    assert lines[0].startswith("'=name") and "'=HYPERLINK" in lines[1] and lines[2].startswith("'  @cmd")
    assert lines[1].endswith(",-5") and lines[3] == "plain,2"      # numbers stay numbers
