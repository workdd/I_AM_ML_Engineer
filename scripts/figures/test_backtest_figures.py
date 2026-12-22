"""옮겨 적은 수치가 원문과 맞는지, 생성한 SVG 가 깨지지 않았는지 확인한다."""
import xml.etree.ElementTree as ET

import pytest

import backtest_figures as b

BY = {m[0]: m for m in b.METHODS}


def test_total_time_decreases_step_by_step():
    times = [m[3] for m in b.METHODS]
    assert times == [163.6, 68.8, 58.4, 15.8, 4.4, 3.5, 3.3, 3.1, 1.6]
    assert times == sorted(times, reverse=True)


def test_memory_min_is_sqlite_not_streaming():
    assert min(b.METHODS, key=lambda m: m[6])[0] == "①"
    assert min((m for m in b.METHODS if m[2] == "parquet"), key=lambda m: m[6])[0] == "⑨"


def test_sum_gaps():
    gaps = b.sum_gaps()
    assert gaps["①"] == 0 and gaps["④"] == -1.3 and gaps["⑦"] == 1.7
    assert [k for k, v in gaps.items() if abs(v) > 1] == ["④", "⑦"]


def test_reuse_model_reproduces_measurements():
    r, c = b.reuse_model()
    assert r + 9 * c == pytest.approx(b.SWEEP_REUSE)
    assert 9 * (r + c) == pytest.approx(b.SWEEP_FULL)
    assert 2 < b.crossover() < 3


@pytest.mark.parametrize("name,fn", b.FIGS)
def test_svg_is_well_formed(name, fn):
    root = ET.fromstring(fn())
    assert root.get("viewBox")
    assert root.find("{http://www.w3.org/2000/svg}title").text
