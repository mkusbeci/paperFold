"""Text editing of OpenFOAM boundary entries for the chunked URANS coupling (no OpenFOAM needed)."""
from paperfold.cfd.urans import replace_block, replace_entry

U = """boundaryField
{
    farfield
    {
        type            uniformInletOutlet;
        uniformInletValue
        {
            type            table;
            values          1((0 (6 0 0.3)));
        }
        value           nonuniform List<vector> 2
(
(6 0 0.3)
(6 0 0.3)
)
;
    }
    paper { type MRFnoSlip; value uniform (0 0 0); }
}
"""


def test_replace_dict_valued_entry():
    s = replace_entry(U, "farfield", "uniformInletValue", "table ((0 (1 2 3)) (0.01 (4 5 6)))")
    assert "table ((0 (1 2 3)) (0.01 (4 5 6)));" in s
    assert "type            table;" not in s
    assert "paper { type MRFnoSlip; value uniform (0 0 0); }" in s       # rest untouched
    assert s.count("{") == s.count("}")


def test_replace_list_valued_entry():
    s = replace_entry(U, "farfield", "value", "uniform (1 1 1)")
    assert "value uniform (1 1 1);" in s.replace("  ", " ").replace("  ", " ") or "uniform (1 1 1);" in s
    assert "(6 0 0.3)\n(6 0 0.3)" not in s
    assert s.count("{") == s.count("}")


def test_replace_block():
    s = replace_block(U, "paper", " type noSlip; ")
    assert "paper { type noSlip; }" in s
    assert "uniformInletOutlet" in s
