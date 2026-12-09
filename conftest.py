"""Repo-wide test isolation.

SommLLM init touches machine-wide state under ~/.somm (the fleet
registry, plans.toml). Point both at per-test temp files so the suite
never reads or writes the developer's real fleet metadata.
"""

from __future__ import annotations

import os

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("live Ollama")
    group.addoption(
        "--live-ollama-url",
        help="Opt in to Ollama smoke tests at this explicit endpoint.",
    )
    group.addoption("--live-ollama-model", help="Text model for the opt-in Ollama smoke tests.")


@pytest.fixture(scope="session")
def live_ollama(pytestconfig):
    url = pytestconfig.getoption("--live-ollama-url")
    if not url:
        pytest.skip("live Ollama requires --live-ollama-url")

    import httpx

    url = url.rstrip("/")
    with httpx.Client(trust_env=False, timeout=2) as client:
        response = client.get(f"{url}/api/tags")
        response.raise_for_status()
    names = [model["name"] for model in response.json()["models"] if model.get("name")]
    return url, names


@pytest.fixture(scope="session")
def live_ollama_text(live_ollama, pytestconfig):
    url, names = live_ollama
    model = pytestconfig.getoption("--live-ollama-model")
    if model is None:
        model = next((name for name in names if "embed" not in name.lower()), None)
    if not model:
        pytest.skip("Ollama has no text model installed")
    return url, model


@pytest.fixture(autouse=True)
def _isolate_somm_machine_state(tmp_path_factory, monkeypatch):
    # The developer's own SOMM_* policy must not leak in: an operator shell
    # exporting SOMM_BUDGET_DEFAULT_CAP_USD_DAILY gave every "no cap" test a
    # cap. Tests that need a SOMM_* variable set it themselves.
    for name in [k for k in os.environ if k.startswith("SOMM_")]:
        monkeypatch.delenv(name, raising=False)
    d = tmp_path_factory.mktemp("somm-home")
    monkeypatch.setenv("SOMM_REGISTRY_PATH", str(d / "registry.json"))
    monkeypatch.setenv("SOMM_PLANS_PATH", str(d / "plans.toml"))
    # The owner's data-boundary file decides which routes a workload may
    # use; a developer's real ~/.somm/boundary.toml must never steer a test.
    monkeypatch.setenv("SOMM_BOUNDARY_PATH", str(d / "boundary.toml"))
    # Cross-project mirroring defaults on; without these two a test's
    # SommLLM would replicate its calls into the developer's real
    # ~/.somm/global.sqlite. Tests that exercise mirroring set their own.
    monkeypatch.setenv("SOMM_GLOBAL_PATH", str(d / "global.sqlite"))
    monkeypatch.setenv("SOMM_CROSS_PROJECT", "0")
    # A machine with a Somm ChatGPT seat has ~/.config/somm/chatgpt.json with
    # the direct-use scope; without this the `chatgpt` pinned-only provider
    # builds in every test that lists the seats.
    monkeypatch.setenv("SOMM_CHATGPT_AUTH_FILE", str(d / "chatgpt.json"))
    # OpenRouter's ZDR evidence is fetched live under a strict boundary. No
    # test reaches the network: the fetch fails (no evidence) unless a test
    # supplies its own, and each test starts with an empty in-process memo.
    from somm.providers import openrouter_evidence

    monkeypatch.setattr(openrouter_evidence, "_memo", {"evidence": None, "next_check": 0.0})

    def _no_network():
        raise OSError("tests do not fetch OpenRouter evidence")

    monkeypatch.setattr(openrouter_evidence, "_fetch", _no_network)
