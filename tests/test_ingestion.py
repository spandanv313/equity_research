import pandas as pd
from modules.ingestion import scrape_economic_times_archive

def test_scraper_runs(monkeypatch):
    # Mock requests.get to avoid hitting live website in CI
    class MockResponse:
        def __init__(self, text): self.text = text
        def raise_for_status(self): return None

    monkeypatch.setattr("requests.get", lambda *a, **k: MockResponse("<html></html>"))
    df = scrape_economic_times_archive(44562, 44562)
    assert isinstance(df, pd.DataFrame)