"""contributions/<프로젝트>/ 를 사이트의 "오픈소스 기여" 메뉴로 옮기는 부분을 확인한다."""
from pathlib import Path

import build_docs as b


def _make(tmp_path: Path) -> Path:
    src = tmp_path / "contributions" / "proj"
    src.mkdir(parents=True)
    (src / "README.md").write_text("# 프로젝트 기여 정리\n\n[히스토리](history.md)\n", encoding="utf-8")
    (src / "history.md").write_text("# 히스토리\n", encoding="utf-8")
    (src / "code.md").write_text("# 코드\n", encoding="utf-8")
    return tmp_path / "contributions"


def test_contribution_readme_becomes_index(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "CONTRIBUTIONS", _make(tmp_path))
    monkeypatch.setattr(b, "DOCS", tmp_path / "docs")
    (tmp_path / "docs").mkdir()
    got = b.copy_contributions()
    dst = tmp_path / "docs" / "contributions" / "proj"
    assert (dst / "index.md").exists() and not (dst / "README.md").exists()
    assert got == [("프로젝트 기여 정리", "contributions/proj/index.md",
                    [("코드", "contributions/proj/code.md"),
                     ("히스토리", "contributions/proj/history.md")])]


def test_summary_lists_contributions(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "DOCS", tmp_path)
    contribs = [("정리", "contributions/p/index.md", [("히스토리", "contributions/p/history.md")])]
    b.write_summary({}, (), contribs)
    text = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "* 오픈소스 기여\n    * [정리](contributions/p/index.md)\n" \
           "        * [히스토리](contributions/p/history.md)\n" in text


def test_home_link_to_contribution_readme_points_to_index(tmp_path):
    page = tmp_path / "index.md"
    page.write_text("[기여](contributions/proj/README.md)\n", encoding="utf-8")
    b._link_out(page)
    assert page.read_text(encoding="utf-8") == "[기여](contributions/proj/index.md)\n"
