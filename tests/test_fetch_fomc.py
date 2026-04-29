import os
import pickle
from datetime import datetime

import pytest
import responses as resp_lib


CALENDARS_HTML = """
<html><body>
<a href="/monetarypolicy/20240131a1.htm">January 2024 Statement</a>
<a href="/monetarypolicy/20231213a1.htm">December 2023 Statement</a>
</body></html>
"""

STATEMENT_HTML = """
<html><body>
<div id="content">
The Federal Reserve decided to maintain the target range for the federal funds rate
at 5-1/4 to 5-1/2 percent. The Committee seeks to achieve maximum employment and
inflation at the rate of 2 percent over the longer run.
</div>
</body></html>
"""


@pytest.fixture(autouse=True)
def patch_session(mocker):
    import fetch_fomc
    fetch_fomc._SESSION = None  # reset singleton


@resp_lib.activate
def test_fetch_fomc_statements_returns_list(tmp_path):
    resp_lib.add(resp_lib.GET,
                 "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
                 body=CALENDARS_HTML, status=200)
    resp_lib.add(resp_lib.GET,
                 "https://www.federalreserve.gov/monetarypolicy/20240131a1.htm",
                 body=STATEMENT_HTML, status=200)
    resp_lib.add(resp_lib.GET,
                 "https://www.federalreserve.gov/monetarypolicy/20231213a1.htm",
                 body=STATEMENT_HTML, status=200)

    cache = str(tmp_path / "fomc.pkl")
    from fetch_fomc import fetch_fomc_statements
    result = fetch_fomc_statements(start_year=2023, cache_path=cache)

    assert isinstance(result, list)
    assert len(result) == 2
    assert all(isinstance(d, datetime) for d, _ in result)
    assert all(isinstance(t, str) and len(t) > 10 for _, t in result)


@resp_lib.activate
def test_date_parsing_from_url():
    resp_lib.add(resp_lib.GET,
                 "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
                 body=CALENDARS_HTML, status=200)
    resp_lib.add(resp_lib.GET,
                 "https://www.federalreserve.gov/monetarypolicy/20240131a1.htm",
                 body=STATEMENT_HTML, status=200)
    resp_lib.add(resp_lib.GET,
                 "https://www.federalreserve.gov/monetarypolicy/20231213a1.htm",
                 body=STATEMENT_HTML, status=200)

    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = os.path.join(tmpdir, "fomc.pkl")
        from fetch_fomc import fetch_fomc_statements
        result = fetch_fomc_statements(start_year=2023, cache_path=cache)
        dates = [d for d, _ in result]
        assert datetime(2024, 1, 31) in dates
        assert datetime(2023, 12, 13) in dates


def test_cache_used_on_second_call(tmp_path, mocker):
    statements = [(datetime(2024, 1, 31), "Some statement text here.")]
    cache = str(tmp_path / "fomc.pkl")
    with open(cache, "wb") as f:
        pickle.dump(statements, f)

    mocker.patch("fetch_fomc._is_stale", return_value=False)
    mock_get = mocker.patch("fetch_fomc._get_with_retry")

    from fetch_fomc import fetch_fomc_statements
    result = fetch_fomc_statements(cache_path=cache)

    mock_get.assert_not_called()
    assert result == statements
