import pytest


@pytest.fixture(autouse=True)
def _run_in_a_temporary_directory(tmp_path, monkeypatch):
    """Agents write .sessions/ and memory files to the working directory; keep
    the tests from filling the project's own."""
    monkeypatch.chdir(tmp_path)
