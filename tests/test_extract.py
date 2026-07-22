"""Shared extractor: company-validity guard + smart_extract fallback. Offline."""

from prospector.signals import extract
from prospector import icp as icp_mod


def test_is_real_company_rejects_geo_and_generic():
    icp = icp_mod.default_icp("x", geos=["Saudi Arabia", "Riyadh"])
    for bad in ["Saudi Arabia", "saudi arabia", "GCC", "Middle East", "Riyadh",
                "the Kingdom", "real estate", "government", "n/a", "", None]:
        assert extract.is_real_company(bad, icp) is False, bad
    for good in ["ROSHN", "Dar Al Arkan", "M squared", "Acme Real Estate"]:
        assert extract.is_real_company(good, icp) is True, good


def test_smart_extract_heuristic_filters_geo(monkeypatch):
    # force heuristic path (no LLM)
    monkeypatch.setattr(extract, "llm_extract", lambda *a, **k: None)
    icp = icp_mod.default_icp("x", geos=["Saudi Arabia"])
    results = [
        {"url": "https://n/1", "title": "Saudi Arabia opens property market", "description": "policy"},
        {"url": "https://n/2", "title": "ROSHN raises money", "description": "deal"},
    ]
    def heuristic(r):
        # naive: company = first two words of title
        return {"company": " ".join(r["title"].split()[:2])}
    out = extract.smart_extract(results, kind="news", icp=icp, heuristic=heuristic)
    companies = [o["company"] for o in out]
    assert "ROSHN raises" in companies
    assert not any("Saudi" in c for c in companies)  # geo dropped


def test_smart_extract_llm_path_filters_geo(monkeypatch):
    icp = icp_mod.default_icp("x", geos=["Saudi Arabia"])
    # llm_extract returns a geo company that must be dropped, and a real one kept
    monkeypatch.setattr(extract.config, "DEEPSEEK_API_KEY", "x")  # have_llm() True
    monkeypatch.setattr(extract, "_llm_disabled", lambda: False)

    def fake_json(prompt, **k):
        return {"items": [
            {"index": 0, "company": "Saudi Arabia", "relevant": True, "summary": "policy"},
            {"index": 1, "company": "ROSHN", "relevant": True, "summary": "raise", "date": "2026-05-01"},
        ]}
    monkeypatch.setattr(extract.llm, "json_complete", fake_json)
    results = [{"url": "https://n/1", "title": "t0", "description": "d0"},
               {"url": "https://n/2", "title": "t1", "description": "d1"}]
    out = extract.llm_extract(results, kind="news", icp=icp)
    assert [o["company"] for o in out] == ["ROSHN"]
