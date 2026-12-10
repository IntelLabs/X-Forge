import pytest


@pytest.fixture(autouse=True)
def _counters_allowed_whatever_this_machine_sets(monkeypatch):
    """Whether counters may be read is this machine's sysctl, not the code under test: no test
    reads it unless it sets its own (``PARANOID_SYSCTLS``)."""
    monkeypatch.setattr("x_forge.core.profiler.PARANOID_SYSCTLS", ())
