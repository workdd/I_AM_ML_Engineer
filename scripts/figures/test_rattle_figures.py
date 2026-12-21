"""옮겨 적은 zlib 배수가 원문 표와 맞는지, SVG 가 깨지지 않았는지 확인한다."""
import xml.etree.ElementTree as ET

import pytest

import rattle_figures as r

D = {name: (comp, dec) for name, comp, dec in r.FASTER_VS_LIBDEFLATE}


def test_held_out_matches_readme_summary():
    # README 요약 "about 1.5x as fast as libdeflate" 는 held-out 해제 1.51
    assert D["held-out"] == (1.69, 1.51)


def test_fresh_small_pieces_lose():
    # 원문: "On fresh 4 KiB pieces, every codec but lean-zip is faster than all of ours."
    assert D["4 KiB fresh"][0] < 1 and D["4 KiB fresh"][1] < 1
    assert min(v for pair in D.values() for v in pair) == D["4 KiB fresh"][0] == 0.21


def test_fresh_is_slower_than_warm():
    for base in ("held-out", "Canterbury", "32 KiB", "4 KiB"):
        warm, fresh = D[base], D[f"{base} fresh"]
        assert fresh[0] < warm[0] and fresh[1] < warm[1]


def test_rows():
    assert len(r.FASTER_VS_LIBDEFLATE) == 9


@pytest.mark.parametrize("name,fn", r.FIGS)
def test_svg_is_well_formed(name, fn):
    root = ET.fromstring(fn())
    assert root.get("viewBox")
    assert root.find("{http://www.w3.org/2000/svg}title").text
