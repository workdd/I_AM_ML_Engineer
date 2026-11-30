"""옮겨 적은 수치가 원문(git log, CHANGELOG, lean-certificates.md)과 맞는지, SVG 가 깨지지 않았는지 확인한다."""
import xml.etree.ElementTree as ET

import pytest

import oo_figures as o


def test_commit_total_matches_git_log():
    assert sum(c for _, c in o.COMMITS) == 1248
    assert max(o.COMMITS, key=lambda mc: mc[1]) == ("2026-09", 316)


def test_stars_roughly_doubled_between_reads():
    (_, _, before, _), (_, _, after, _) = o.READS
    assert (before, after) == (1499, 3135)
    assert round(after / before, 1) == 2.1


def test_shacl_rows_sum_to_120_and_improve():
    for _, p, f, u in o.SHACL_W3C:
        assert p + f + u == o.SHACL_TOTAL
    (_, p0, f0, u0), (_, p1, f1, u1) = o.SHACL_W3C
    assert (p1 - p0, f0 - f1, u0 - u1) == (11, 2, 9)


def test_refute_funnel_is_17_12_10():
    assert [n for _, n, _ in o.REFUTE] == [17, 12, 10]


@pytest.mark.parametrize("name,fn", o.FIGS)
def test_svg_is_well_formed(name, fn):
    root = ET.fromstring(fn())
    assert root.get("viewBox")
    assert root.find("{http://www.w3.org/2000/svg}title").text


@pytest.mark.parametrize("name,fn", o.FIGS)
def test_no_middle_dot_in_figure_text(name, fn):
    assert "·" not in fn()
