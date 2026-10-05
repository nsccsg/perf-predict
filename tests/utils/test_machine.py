import pytest

from perfpredict.utils.heuristics import HeuristicsManager, HeuristicsProfile
from perfpredict.utils.machine import MachineInfo


def test_default_machine_has_profile():
    assert MachineInfo().machine in MachineInfo.MACHINE_PROFILES


def test_constructor_override():
    assert MachineInfo(machine="asp2a").machine == "asp2a"


def test_constructor_override_rejects_unknown():
    with pytest.raises(ValueError, match="not-a-cluster"):
        MachineInfo(machine="not-a-cluster")


def test_process_override(monkeypatch):
    monkeypatch.setattr(MachineInfo, "_process_override", "asp2a")
    assert MachineInfo().machine == "asp2a"


def test_set_override_sets_and_validates(monkeypatch):
    monkeypatch.setattr(MachineInfo, "_process_override", None)
    MachineInfo.set_override("asp2a")
    assert MachineInfo().machine == "asp2a"

    with pytest.raises(ValueError, match="not-a-cluster"):
        MachineInfo.set_override("not-a-cluster")
    # Failed call must not have mutated the override.
    assert MachineInfo._process_override == "asp2a"


def test_heuristics_default_constructor():
    # Regression: the no-arg path read a non-existent `.site_id`
    # attribute on MachineInfo and raised AttributeError.
    hm = HeuristicsManager()
    assert hm.site_id in HeuristicsManager.SITES_PROFILES


def test_scaffold_machine_profile_guarded_until_filled(monkeypatch):
    # Uses a synthetic scaffold so the guard stays under test regardless
    # of whether real site profiles are filled in.
    monkeypatch.setitem(
        MachineInfo.MACHINE_PROFILES,
        "scaffoldtest",
        {"cores_per_node": None},
    )
    info = MachineInfo(machine="scaffoldtest")
    with pytest.raises(NotImplementedError, match="scaffold"):
        info.get_resources()


def test_scaffold_heuristics_profile_guarded_until_filled(monkeypatch):
    scaffold = HeuristicsProfile(
        cpu_min_atoms=0,
        cpu_reg_threshold=0.0,
        cpu_hybrid_threshold=0.0,
        gpu_min_atoms=0,
        gpu_reg_threshold=0.0,
        gpu_hybrid_threshold=0.0,
        cpu_small_reg_mult=0,
        cpu_small_hybrid_mult=0,
        soc_scale=0,
        gpu_type="TBD",
    )
    monkeypatch.setitem(HeuristicsManager.SITES_PROFILES, "scaffoldtest", scaffold)
    with pytest.raises(NotImplementedError, match="scaffold"):
        HeuristicsManager(site_id="scaffoldtest")
