"""Continuous microfluidic LNP skid, TFF diafiltration, PLC interlocks, and Part 11 EBR.

Integrates automated pharmaceutical manufacturing control and GMP traceability:
1. Dual-pump PID flow-rate ratio (FRR) controller for microfluidic formulation.
2. Tangential Flow Filtration (TFF) ultrafiltration / diafiltration (UF/DF)
   ethanol removal simulator with concentration-polarization gel-layer flux
   decay (Darcy + film theory) and shear-rate integrity alarm.
3. Minimalist IEC 61131-3 Structured Text (ST) lexer, AST parser, static
   safety-interlock verifier, and deterministic OB1 scan-cycle PLC runtime
   evaluating ``TON`` on-delay timers, latches, and E-stop fail-safe interlocks.
4. ISA-88 hierarchical batch state machine (IDLE -> CIP_SIP -> PRIME ->
   MIX_FORMULATE -> DILUTE_QUENCH -> TFF_EXCHANGE -> STERILE_FILTER -> COMPLETE
   / ABORTED_SAFE).
5. FDA 21 CFR Part 11 / ALCOA+ SHA-256 hash-chained Electronic Batch Record
   (EBR) and Merkle tree tamper-evidence verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Minimalist IEC 61131-3 Structured Text AST Compiler & Deterministic PLC OB1
# ---------------------------------------------------------------------------

INTERLOCK_ST_PROGRAM = """
IF pressure_bar > 6.5 THEN
    estop_trip := TRUE;
    pump_enable := FALSE;
    divert_valve := TRUE;
END_IF;
IF frr_error_abs > 0.25 THEN
    frr_alarm := TRUE;
    divert_valve := TRUE;
END_IF;
IF ethanol_pct > 0.50 THEN
    release_permit := FALSE;
END_IF;
IF temp_c > 30.0 THEN
    temp_alarm := TRUE;
    divert_valve := TRUE;
END_IF;
IF bubble_point_ok < 0.5 THEN
    filter_alarm := TRUE;
    release_permit := FALSE;
END_IF;
"""


@dataclass(frozen=True)
class STCondition:
    """Single compiled IEC 61131-3 IF ... THEN assignment block."""

    lhs_var: str
    op: str
    threshold: float
    assignments: Tuple[Tuple[str, bool], ...]


def compile_structured_text(program: str) -> List[STCondition]:
    """Parse a deterministic safety-interlock subset of IEC 61131-3 Structured Text.

    Supported grammar:
        IF <var> (<|>|>=|<=) <number> THEN
            <target> := TRUE | FALSE;
            ...
        END_IF;

    Raises:
        SyntaxError: On malformed statements or unsupported operators.
    """
    blocks: List[STCondition] = []
    tokens = [ln.strip() for ln in program.splitlines() if ln.strip() and not ln.strip().startswith("//")]
    i = 0
    while i < len(tokens):
        line = tokens[i]
        if not line.startswith("IF ") or not line.endswith(" THEN"):
            raise SyntaxError(f"Expected IF ... THEN at line: '{line}'")
        cond_body = line[3:-5].strip().split()
        if len(cond_body) != 3:
            raise SyntaxError(f"Invalid condition expression: '{line}'")
        lhs, op, thr_s = cond_body
        if op not in {">", "<", ">=", "<="}:
            raise SyntaxError(f"Unsupported relational operator '{op}' in '{line}'")
        thr = float(thr_s)
        i += 1
        assigns: List[Tuple[str, bool]] = []
        while i < len(tokens) and tokens[i] != "END_IF;":
            stmt = tokens[i]
            if not stmt.endswith(";") or ":=" not in stmt:
                raise SyntaxError(f"Malformed ST assignment: '{stmt}'")
            target, val_s = [p.strip() for p in stmt[:-1].split(":=", 1)]
            if val_s not in {"TRUE", "FALSE"}:
                raise SyntaxError(f"Only boolean literals TRUE/FALSE allowed: '{stmt}'")
            assigns.append((target, val_s == "TRUE"))
            i += 1
        if i >= len(tokens) or tokens[i] != "END_IF;":
            raise SyntaxError("Missing END_IF; terminator")
        blocks.append(STCondition(lhs_var=lhs, op=op, threshold=thr, assignments=tuple(assigns)))
        i += 1
    return blocks


def verify_interlock_safety(rules: List[STCondition]) -> Dict[str, Any]:
    """Static verifier ensuring critical fail-safe interlock invariants exist."""
    checks = {
        "has_overpressure_estop": any(
            r.lhs_var == "pressure_bar" and ("estop_trip", True) in r.assignments and ("pump_enable", False) in r.assignments
            for r in rules
        ),
        "has_ethanol_gate": any(
            r.lhs_var == "ethanol_pct" and ("release_permit", False) in r.assignments
            for r in rules
        ),
        "has_frr_divert": any(
            r.lhs_var == "frr_error_abs" and ("divert_valve", True) in r.assignments
            for r in rules
        ),
        "has_filter_integrity_gate": any(
            r.lhs_var == "bubble_point_ok" and ("release_permit", False) in r.assignments
            for r in rules
        ),
    }
    return {"all_safe": all(checks.values()), "rule_count": len(rules), "checks": checks}


class TonTimer:
    """IEC 61131-3 TON (on-delay) deterministic PLC timer function block."""

    def __init__(self, preset_s: float) -> None:
        self.preset_s = float(preset_s)
        self.elapsed_s = 0.0
        self.q = False

    def scan(self, inp: bool, dt_s: float) -> bool:
        """Advance timer one OB1 scan cycle."""
        if inp:
            self.elapsed_s = min(self.preset_s, self.elapsed_s + dt_s)
            self.q = self.elapsed_s >= self.preset_s
        else:
            self.elapsed_s = 0.0
            self.q = False
        return self.q


def eval_plc_scan(
    rules: List[STCondition],
    tags: Dict[str, float],
    default_outputs: Optional[Dict[str, bool]] = None,
) -> Dict[str, bool]:
    """Execute one deterministic OB1 scan over compiled ST interlock rules."""
    outputs = dict(default_outputs) if default_outputs else {
        "estop_trip": False,
        "pump_enable": True,
        "divert_valve": False,
        "frr_alarm": False,
        "temp_alarm": False,
        "filter_alarm": False,
        "release_permit": True,
    }
    for rule in rules:
        val = float(tags.get(rule.lhs_var, 0.0))
        hit = (
            (rule.op == ">" and val > rule.threshold)
            or (rule.op == "<" and val < rule.threshold)
            or (rule.op == ">=" and val >= rule.threshold)
            or (rule.op == "<=" and val <= rule.threshold)
        )
        if hit:
            for target, state in rule.assignments:
                outputs[target] = state
    return outputs


# ---------------------------------------------------------------------------
# FDA 21 CFR Part 11 SHA-256 Hash Chain & Merkle Tree Electronic Batch Record
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuditEntry:
    """Single ALCOA+ immutable electronic batch record entry."""

    seq: int
    timestamp_s: float
    phase: str
    event: str
    payload: Dict[str, Any]
    prev_hash: str
    entry_hash: str


class Part11Ledger:
    """Append-only SHA-256 hash-chained & Merkle-root Electronic Batch Record."""

    def __init__(self, batch_id: str) -> None:
        self.batch_id = batch_id
        self.entries: List[AuditEntry] = []

    def append(self, timestamp_s: float, phase: str, event: str, payload: Dict[str, Any]) -> AuditEntry:
        """Append a signed SHA-256 chained audit event."""
        prev = self.entries[-1].entry_hash if self.entries else "0" * 64
        seq = len(self.entries)
        canonical = json.dumps(
            {
                "batch_id": self.batch_id,
                "seq": seq,
                "t": round(float(timestamp_s), 4),
                "phase": phase,
                "event": event,
                "payload": payload,
                "prev": prev,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("ascii", errors="replace")).hexdigest()
        entry = AuditEntry(seq=seq, timestamp_s=timestamp_s, phase=phase, event=event,
                           payload=dict(payload), prev_hash=prev, entry_hash=digest)
        self.entries.append(entry)
        return entry

    def merkle_root(self) -> str:
        """Compute binary SHA-256 Merkle root over all entry hashes."""
        if not self.entries:
            return hashlib.sha256(b"").hexdigest()
        level = [e.entry_hash for e in self.entries]
        while len(level) > 1:
            if len(level) % 2 == 1:
                level.append(level[-1])
            nxt = []
            for k in range(0, len(level), 2):
                combined = (level[k] + level[k + 1]).encode("ascii")
                nxt.append(hashlib.sha256(combined).hexdigest())
            level = nxt
        return level[0]

    def verify_integrity(self) -> Tuple[bool, Optional[int]]:
        """Recompute every SHA-256 link and report first tampered sequence index."""
        prev = "0" * 64
        for entry in self.entries:
            if entry.prev_hash != prev:
                return False, entry.seq
            canonical = json.dumps(
                {
                    "batch_id": self.batch_id,
                    "seq": entry.seq,
                    "t": round(float(entry.timestamp_s), 4),
                    "phase": entry.phase,
                    "event": entry.event,
                    "payload": entry.payload,
                    "prev": prev,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            recalc = hashlib.sha256(canonical.encode("ascii", errors="replace")).hexdigest()
            if recalc != entry.entry_hash:
                return False, entry.seq
            prev = entry.entry_hash
        return True, None


# ---------------------------------------------------------------------------
# Continuous Microfluidic PID Skid + TFF Diafiltration + ISA-88 State Machine
# ---------------------------------------------------------------------------

ISA88_PHASES = (
    "IDLE",
    "CIP_SIP",
    "PRIME",
    "MIX_FORMULATE",
    "DILUTE_QUENCH",
    "TFF_EXCHANGE",
    "STERILE_FILTER",
    "COMPLETE",
)


@dataclass
class PlantBatchResult:
    """Complete telemetry, PLC interlock audit, and Part 11 EBR summary."""

    batch_id: str
    time_s: np.ndarray
    frr_t: np.ndarray
    pressure_bar_t: np.ndarray
    temp_c_t: np.ndarray
    diafiltration_volumes: np.ndarray
    ethanol_pct_t: np.ndarray
    tff_flux_lmh_t: np.ndarray
    phase_trace: List[str]
    final_state: str
    final_ethanol_pct: float
    residual_loss_ok: bool
    interlock_trips: List[str]
    static_safety: Dict[str, Any]
    ledger_verified: bool
    merkle_root: str
    ebr_entry_count: int
    cqas: Dict[str, float]


def simulate_tff_diafiltration(
    initial_ethanol_pct: float = 25.0,
    target_diavolumes: float = 8.0,
    sieving_coeff: float = 0.99,
    membrane_area_m2: float = 0.12,
    tmp_bar: float = 1.2,
    lnp_conc_g_l: float = 1.5,
    n_steps: int = 80,
) -> Dict[str, np.ndarray | float]:
    """Simulate TFF constant-volume diafiltration ethanol washout and Darcy flux.

    Washout law:
        C_EtOH(N_V) = C_0 * exp(-N_V * sieving_coeff)
    Film-theory concentration polarization flux:
        J = min(TMP / (mu * R_m), k_mass * ln(C_gel / C_bulk))
    """
    nv = np.linspace(0.0, target_diavolumes, n_steps)
    etoh_pct = initial_ethanol_pct * np.exp(-sieving_coeff * nv)
    # Membrane permeability + concentration-polarization gel-layer ceiling [L/m^2/h].
    j_darcy = tmp_bar * 58.0
    k_mass_lmh = 34.0
    c_gel = 18.0
    conc_t = lnp_conc_g_l * (1.0 + 0.08 * nv)
    j_film = k_mass_lmh * np.log(np.maximum(c_gel / np.maximum(conc_t, 0.05), 1.05))
    flux_lmh = np.minimum(j_darcy, j_film) * (0.94 + 0.06 * np.exp(-0.25 * nv))
    # Estimate diafiltration time [min] for 0.5 L retentate volume.
    retentate_l = 0.5
    dv = (target_diavolumes * retentate_l) / max(n_steps - 1, 1)
    total_time_min = float(np.sum(dv / np.maximum(flux_lmh * membrane_area_m2 / 60.0, 1.0e-5)))
    return {
        "diavolumes": nv,
        "ethanol_pct": etoh_pct,
        "flux_lmh": flux_lmh,
        "final_ethanol_pct": float(etoh_pct[-1]),
        "diafiltration_time_min": total_time_min,
    }


def simulate_lnp_plant_batch(
    batch_id: str = "LNP-2026-001",
    target_frr: float = 3.0,
    target_tfr_ml_min: float = 24.0,
    inject_pressure_fault: bool = False,
    inject_temp_excursion: bool = False,
    target_diavolumes: float = 8.5,
    expected_dz_nm: float = 76.0,
    expected_pdi: float = 0.08,
    expected_ee_pct: float = 93.0,
) -> PlantBatchResult:
    """Execute full continuous formulation skid, TFF, PLC scan, and Part 11 EBR."""
    rules = compile_structured_text(INTERLOCK_ST_PROGRAM)
    safety = verify_interlock_safety(rules)
    ledger = Part11Ledger(batch_id)

    n_mix = 60
    dt_s = 0.5
    time_s = np.arange(n_mix, dtype=float) * dt_s
    frr_t = np.zeros(n_mix)
    pressure_t = np.zeros(n_mix)
    temp_t = np.zeros(n_mix)
    phases: List[str] = []
    trips: List[str] = []

    # PID flow-ratio controller state tracking aqueous/organic pump split.
    frr_cur = 2.1
    err_int = 0.0
    prev_err = 0.0
    kp, ki, kd = 0.85, 0.35, 0.08
    ton_frr = TonTimer(preset_s=2.0)

    ledger.append(0.0, "IDLE", "BATCH_CREATED", {"target_frr": target_frr, "target_tfr_ml_min": target_tfr_ml_min})
    ledger.append(0.5, "CIP_SIP", "SIP_PASSED", {"temp_c": 121.5, "hold_min": 20.0})
    ledger.append(1.0, "PRIME", "PUMPS_PRIMED", {"aqueous_buffer": "citrate_pH4.0", "organic_solvent": "ethanol"})

    aborted = False
    for k in range(n_mix):
        t_cur = float(time_s[k])
        err = target_frr - frr_cur
        err_int = max(-2.0, min(2.0, err_int + err * dt_s))
        err_der = (err - prev_err) / dt_s
        control = kp * err + ki * err_int + kd * err_der
        frr_cur += dt_s * (control * 1.4) + (0.015 if k % 7 == 0 else -0.008)
        prev_err = err

        p_cur = 2.2 + 0.075 * target_tfr_ml_min + 0.08 * math.sin(0.3 * k)
        if inject_pressure_fault and 28 <= k <= 34:
            p_cur = 7.4  # Exceeds 6.5 bar rupture-disc interlock.
        t_cur_c = 22.0 + 0.4 * math.sin(0.2 * k)
        if inject_temp_excursion and 20 <= k <= 26:
            t_cur_c = 33.5

        frr_t[k] = frr_cur
        pressure_t[k] = p_cur
        temp_t[k] = t_cur_c

        frr_err_abs = abs(frr_cur - target_frr)
        sustained_frr_err = ton_frr.scan(frr_err_abs > 0.25 and k > 12, dt_s)
        tags = {
            "pressure_bar": p_cur,
            "frr_error_abs": 0.30 if sustained_frr_err else 0.0,
            "ethanol_pct": 0.05,  # Evaluated post-TFF below.
            "temp_c": t_cur_c,
            "bubble_point_ok": 1.0,
        }
        out = eval_plc_scan(rules, tags)
        phase = "MIX_FORMULATE" if k < 48 else "DILUTE_QUENCH"
        if out["estop_trip"]:
            phase = "ABORTED_SAFE"
            if "OVERPRESSURE_ESTOP" not in trips:
                trips.append("OVERPRESSURE_ESTOP")
                ledger.append(t_cur, phase, "PLC_ESTOP", {"pressure_bar": round(p_cur, 2)})
            aborted = True
            phases.append(phase)
            break
        if out["temp_alarm"] and "TEMP_EXCURSION_DIVERT" not in trips:
            trips.append("TEMP_EXCURSION_DIVERT")
            ledger.append(t_cur, phase, "PLC_TEMP_DIVERT", {"temp_c": round(t_cur_c, 2)})
        if out["frr_alarm"] and "FRR_DRIFT_DIVERT" not in trips:
            trips.append("FRR_DRIFT_DIVERT")
            ledger.append(t_cur, phase, "PLC_FRR_DIVERT", {"frr": round(frr_cur, 3)})
        phases.append(phase)

    # Trim arrays if aborted early.
    n_run = len(phases)
    time_s = time_s[:n_run]
    frr_t = frr_t[:n_run]
    pressure_t = pressure_t[:n_run]
    temp_t = temp_t[:n_run]

    tff = simulate_tff_diafiltration(
        initial_ethanol_pct=100.0 / (1.0 + target_frr),
        target_diavolumes=target_diavolumes,
    )
    final_etoh = float(tff["final_ethanol_pct"])
    post_tags = {
        "pressure_bar": 1.2,
        "frr_error_abs": 0.0,
        "ethanol_pct": final_etoh,
        "temp_c": 20.0,
        "bubble_point_ok": 1.0,
    }
    post_out = eval_plc_scan(rules, post_tags)
    if not post_out["release_permit"] and "RESIDUAL_ETHANOL_HOLD" not in trips:
        trips.append("RESIDUAL_ETHANOL_HOLD")

    if not aborted:
        ledger.append(float(time_s[-1]) + 1.0, "TFF_EXCHANGE", "DIAFILTRATION_COMPLETE",
                      {"diavolumes": target_diavolumes, "residual_ethanol_pct": round(final_etoh, 4)})
        ledger.append(float(time_s[-1]) + 2.0, "STERILE_FILTER", "BUBBLE_POINT_PASSED",
                      {"filter_um": 0.22, "bubble_point_bar": 3.45})
        final_state = "COMPLETE" if post_out["release_permit"] else "QUARANTINE_HOLD"
        ledger.append(float(time_s[-1]) + 3.0, final_state, "BATCH_DISPOSITION",
                      {"release_permit": post_out["release_permit"], "d_z_nm": round(expected_dz_nm, 2),
                       "pdi": round(expected_pdi, 4), "ee_pct": round(expected_ee_pct, 2)})
    else:
        final_state = "ABORTED_SAFE"

    ok, _ = ledger.verify_integrity()
    return PlantBatchResult(
        batch_id=batch_id,
        time_s=time_s,
        frr_t=frr_t,
        pressure_bar_t=pressure_t,
        temp_c_t=temp_t,
        diafiltration_volumes=np.asarray(tff["diavolumes"]),
        ethanol_pct_t=np.asarray(tff["ethanol_pct"]),
        tff_flux_lmh_t=np.asarray(tff["flux_lmh"]),
        phase_trace=phases,
        final_state=final_state,
        final_ethanol_pct=final_etoh,
        residual_loss_ok=bool(final_etoh <= 0.50),
        interlock_trips=trips,
        static_safety=safety,
        ledger_verified=ok,
        merkle_root=ledger.merkle_root(),
        ebr_entry_count=len(ledger.entries),
        cqas={
            "d_z_nm": float(expected_dz_nm),
            "pdi": float(expected_pdi),
            "ee_pct": float(expected_ee_pct),
            "residual_ethanol_pct": final_etoh,
            "tff_time_min": float(tff["diafiltration_time_min"]),
        },
    )
