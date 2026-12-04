"""guardian decider: pure zustandsmaschine. kein io, kein payload-zugriff –
der decider sieht nur metadata (SourceKind) + zustand und liefert eine Action.
der agent darf keine sperre lösen: user_unlock() wird nur vom tui/user aufgerufen."""

from dataclasses import dataclass, replace
from enum import Enum


class Action(str, Enum):
    PASS = "pass"
    WARN = "warn"
    QUARANTINE = "quarantine"
    BLOCK_CALL = "block_call"
    ASK_USER = "ask_user"
    NET_LOCK = "net_lock"


@dataclass
class Verdict:
    flag: bool
    criteria: str          # "injection" | "hidden_unicode" | "egress_mismatch" | "timeout" | "ok" | ...
    confidence: float | None
    detector: str          # "regex" | "granite" | "regex+granite"


@dataclass
class SourceKind:
    """metadata für den decider – niemals der payload selbst."""
    tool: str              # "webfetch" | "mcp:<server>:<tool>" | "bash"
    egress: bool           # verlässt der call das system?
    net_on: bool           # session net status zum zeitpunkt des calls
    kind: str = "result"   # "call" (pre-flight) | "result" (nach tool-ausführung)


@dataclass
class GuardianState:
    turn_tainted: bool = False        # tainted im aktuellen turn
    egress_denied: int = 0            # abgelehnte egress-freigaben (session-weit)
    net_locked: bool = False          # guardian net lock aktiv
    egress_approved_turn: bool = False  # user hat egress für diesen turn freigegeben


@dataclass
class GuardianConfig:
    on_flag_call: str = "block"        # "block" | "warn"
    on_flag_result: str = "quarantine"  # "quarantine" | "warn"
    net_lock: int = 3                  # denied egress asks bis net lock, 0 = aus


def decide(verdict, source, state, cfg):
    """pure: (verdict | None, source, state, cfg) → (Action, neue state).

    prioritätenfolge (wie in der README-sektion guardian beschrieben):
    1. net_locked + egress-call → BLOCK_CALL (nur user-unlock löst)
    2. result + flag → QUARANTINE (default, setzt turn_tainted) oder WARN
    3. result ohne flag → PASS
    4. egress-call + flag → BLOCK_CALL (default) oder WARN
    5. egress-call + tainted + nicht approved → ASK_USER (einmal pro turn, siehe decide_user_answer)
    6. sonst → PASS
    """
    if source.kind == "call":
        if state.net_locked and source.egress:
            return Action.BLOCK_CALL, state
        if not source.egress:
            return Action.PASS, state
        if verdict is not None and verdict.flag:
            if cfg.on_flag_call == "warn":
                return Action.WARN, state
            return Action.BLOCK_CALL, state
        if state.turn_tainted and not state.egress_approved_turn:
            return Action.ASK_USER, state
        return Action.PASS, state
    # result check
    if verdict is None or not verdict.flag:
        return Action.PASS, state
    # WARN taintet ebenfalls: sonst wären ask/net_lock im default (on_flag.result: warn)
    # wirkungslos – die taint-logik greift nur bei einem tainted turn
    if cfg.on_flag_result == "warn":
        return Action.WARN, replace(state, turn_tainted=True)
    return Action.QUARANTINE, replace(state, turn_tainted=True)


def decide_user_answer(approved, source, state, cfg):
    """antwort des users auf ASK_USER (egress-freigabe im tainted turn).
    ja → gilt für den rest des turns (PASS). nein → BLOCK_CALL, egress_denied += 1,
    ab net_lock denied → NET_LOCK (decider setzt den lock, lösen kann ihn nur der user)."""
    if approved:
        return Action.PASS, replace(state, egress_approved_turn=True)
    st = replace(state, egress_denied=state.egress_denied + 1)
    if cfg.net_lock and st.egress_denied >= cfg.net_lock:
        return Action.NET_LOCK, replace(st, net_locked=True)
    return Action.BLOCK_CALL, st


def new_turn(state):
    """neue user-nachricht: turn-scope zurücksetzen, session-scope (denied, lock) bleibt."""
    return replace(state, turn_tainted=False, egress_approved_turn=False)


def user_unlock(state):
    """net lock aufheben – nur durch den user (tui), nie durch den agent/decider-flow.
    egress_denied wird auf 0 zurückgesetzt: sonst wäre nach dem unlock ein weiterer deny
    sofort wieder beim lock."""
    return replace(state, net_locked=False, egress_denied=0)
