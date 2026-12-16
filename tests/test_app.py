import pytest

import scan2cast as app
import scan2cast_core as core
from conftest import horseshoe


def test_build_all_reports_percent_across_both_arches():
    seen = []
    out = app.build_all({"upper": horseshoe(), "lower": horseshoe()}, (8, 0, 4),
                        lambda pct, text: seen.append((pct, text)), workers=1)
    pcts = [p for p, _ in seen]
    assert pcts == sorted(pcts) and pcts[-1] == 100
    assert any(p == 50 for p in pcts)                  # upper done = halfway
    assert seen[0][1].startswith("Upper arch") and seen[-1][1].startswith("Lower arch")
    assert set(out) == {"upper", "lower"}
    assert all(report["watertight"] for _, report in out.values())


def test_build_all_stops_when_asked():
    with pytest.raises(core.Cancelled):
        app.build_all({"upper": horseshoe()}, (8, 0, 4), lambda *a: None, lambda: True)
