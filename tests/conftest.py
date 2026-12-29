"""Shared deterministic pytest fixtures for Micella tests."""

from __future__ import annotations

import pytest

from micella.lipids import clinical_formulation_presets


@pytest.fixture
def presets():
    return clinical_formulation_presets()


@pytest.fixture
def sm102(presets):
    return presets["Spikevax_SM102"]


@pytest.fixture
def alc0315(presets):
    return presets["Comirnaty_ALC0315"]


@pytest.fixture
def mc3(presets):
    return presets["Onpattro_MC3"]
