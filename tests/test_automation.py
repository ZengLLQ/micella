"""Tests for TFF diafiltration, IEC 61131-3 PLC compiler/interlocks & Part 11 EBR."""

from __future__ import annotations

import pytest

from micella.automation import (
    INTERLOCK_ST_PROGRAM,
    Part11Ledger,
    TonTimer,
    compile_structured_text,
    eval_plc_scan,
    simulate_lnp_plant_batch,
    simulate_tff_diafiltration,
    verify_interlock_safety,
)


def test_iec61131_st_compiler_safety_and_ton_timer():
    rules = compile_structured_text(INTERLOCK_ST_PROGRAM)
    assert len(rules) == 5
    safety = verify_interlock_safety(rules)
    assert safety["all_safe"] is True

    # Overpressure trips E-stop and disables pumps.
    trip = eval_plc_scan(rules, {"pressure_bar": 7.2, "ethanol_pct": 0.1, "bubble_point_ok": 1.0})
    assert trip["estop_trip"] is True and trip["pump_enable"] is False and trip["divert_valve"] is True

    # Malformed ST raises SyntaxError cleanly.
    with pytest.raises(SyntaxError):
        compile_structured_text("IF x == 1 THEN\n  y := TRUE;\nEND_IF;")

    # TON on-delay timer activates strictly at preset elapsed time.
    ton = TonTimer(preset_s=1.5)
    assert ton.scan(True, 0.5) is False
    assert ton.scan(True, 0.5) is False
    assert ton.scan(True, 0.6) is True
    assert ton.scan(False, 0.5) is False


def test_tff_washout_plant_fault_injection_and_part11_tamper():
    tff = simulate_tff_diafiltration(initial_ethanol_pct=25.0, target_diavolumes=9.0)
    assert float(tff["final_ethanol_pct"]) < 0.05
    assert float(tff["diafiltration_time_min"]) > 0.0

    ok_batch = simulate_lnp_plant_batch("BAT-OK", inject_pressure_fault=False, target_diavolumes=9.0)
    assert ok_batch.final_state == "COMPLETE"
    assert ok_batch.residual_loss_ok is True
    assert ok_batch.ledger_verified is True

    # Fault injection triggers overpressure E-stop abort!
    flt_batch = simulate_lnp_plant_batch("BAT-FLT", inject_pressure_fault=True, target_diavolumes=9.0)
    assert flt_batch.final_state == "ABORTED_SAFE"
    assert "OVERPRESSURE_ESTOP" in flt_batch.interlock_trips

    # Low diavolumes triggers residual ethanol quarantine hold.
    hold_batch = simulate_lnp_plant_batch("BAT-HOLD", target_diavolumes=2.0)
    assert hold_batch.final_state == "QUARANTINE_HOLD"
    assert "RESIDUAL_ETHANOL_HOLD" in hold_batch.interlock_trips

    # Part 11 SHA-256 chain & Merkle tamper detection.
    ledger = Part11Ledger("GMP-TEST")
    ledger.append(0.0, "IDLE", "START", {"op": "auto"})
    ledger.append(5.0, "MIX", "SAMPLE", {"dz": 76.0})
    r1 = ledger.merkle_root()
    assert ledger.verify_integrity() == (True, None)
    ledger.entries[0].payload["op"] = "tampered"
    assert ledger.verify_integrity() == (False, 0)
    ledger2 = Part11Ledger("GMP-TEST")
    ledger2.append(0.0, "IDLE", "START", {"op": "auto"})
    ledger2.append(5.0, "MIX", "SAMPLE", {"dz": 76.0})
    assert ledger2.merkle_root() == r1
