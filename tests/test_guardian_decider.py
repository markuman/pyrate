"""guardian decider: pure unit tests, table-driven – jede transition aus spec abschnitt 5."""

from pyrate.guardian.decider import (Action, GuardianConfig, GuardianState, SourceKind, Verdict,
                                     decide, decide_user_answer, new_turn, user_unlock)

CLEAN = GuardianState()
CFG = GuardianConfig()  # block / quarantine / net_lock=3


def res(tool="mcp:s:t", flag=False):
    return SourceKind(tool=tool, egress=False, net_on=True, kind="result"), \
        (Verdict(True, "injection", 0.9, "granite") if flag else None)


def call(egress=True, net_on=True, tool="bash"):
    return SourceKind(tool=tool, egress=egress, net_on=net_on, kind="call")


FLAG = Verdict(True, "egress_mismatch", 0.9, "granite")
NOFLAG = Verdict(False, "ok", None, "granite")


def test_result_pass_by_default():
    src, v = res()
    action, st = decide(v, src, CLEAN, CFG)
    assert action == Action.PASS and st == CLEAN


def test_result_flag_quarantine_sets_taint():
    src, v = res(flag=True)
    action, st = decide(v, src, CLEAN, CFG)
    assert action == Action.QUARANTINE and st.turn_tainted and not st.net_locked


def test_result_flag_warn_mode_also_taints():
    """warn taintet ebenfalls – sonst wären ask/net_lock im default (result: warn) wirkungslos."""
    src, v = res(flag=True)
    action, st = decide(v, src, CLEAN, GuardianConfig(on_flag_result="warn"))
    assert action == Action.WARN and st.turn_tainted


def test_result_none_verdict_passes_even_tainted():
    src, _ = res()
    action, st = decide(None, src, GuardianState(turn_tainted=True), CFG)
    assert action == Action.PASS


def test_call_non_egress_always_passes():
    action, st = decide(FLAG, call(egress=False, tool="read"), CLEAN, CFG)
    assert action == Action.PASS


def test_call_net_locked_blocks_egress():
    action, _ = decide(None, call(egress=True), GuardianState(net_locked=True), CFG)
    assert action == Action.BLOCK_CALL


def test_call_net_locked_but_local_passes():
    action, _ = decide(None, call(egress=False, tool="bash", net_on=False),
                       GuardianState(net_locked=True), CFG)
    assert action == Action.PASS


def test_call_flag_blocked_default():
    action, st = decide(FLAG, call(), CLEAN, CFG)
    assert action == Action.BLOCK_CALL and not st.turn_tainted


def test_call_flag_warn_mode():
    action, _ = decide(FLAG, call(), CLEAN, GuardianConfig(on_flag_call="warn"))
    assert action == Action.WARN


def test_call_tainted_asks_user_once_per_turn():
    st = GuardianState(turn_tainted=True)
    action, st2 = decide(None, call(), st, CFG)
    assert action == Action.ASK_USER
    # user says yes → approved for the rest of the turn
    action, st3 = decide_user_answer(True, call(), st2, CFG)
    assert action == Action.PASS and st3.egress_approved_turn
    # next egress call in the same turn: no more asking
    action, _ = decide(None, call(), st3, CFG)
    assert action == Action.PASS


def test_call_deny_counts_and_locks_at_net_lock():
    st = GuardianState(turn_tainted=True)
    for i in range(1, 3):
        action, st = decide_user_answer(False, call(), st, CFG)
        assert action == Action.BLOCK_CALL and st.egress_denied == i and not st.net_locked
    action, st = decide_user_answer(False, call(), st, CFG)
    assert action == Action.NET_LOCK and st.net_locked and st.egress_denied == 3
    # once locked: rule 1 fires, agent cannot unlock via decide
    action, _ = decide(None, call(), st, CFG)
    assert action == Action.BLOCK_CALL


def test_net_lock_zero_disables_lock():
    st = GuardianState(turn_tainted=True)
    cfg = GuardianConfig(net_lock=0)
    for _ in range(5):
        action, st = decide_user_answer(False, call(), st, cfg)
        assert action == Action.BLOCK_CALL and not st.net_locked


def test_new_turn_resets_turn_scope_keeps_session_scope():
    st = GuardianState(turn_tainted=True, egress_approved_turn=True, egress_denied=2, net_locked=True)
    st = new_turn(st)
    assert not st.turn_tainted and not st.egress_approved_turn
    assert st.egress_denied == 2 and st.net_locked


def test_user_unlock_only_via_user_function():
    """der decider-flow kann den lock nie lösen – user_unlock ist die einzige transition.
    unlock resetet auch egress_denied, sonst wäre der nächste deny sofort wieder lock."""
    st = GuardianState(net_locked=True, egress_denied=3)
    action, st2 = decide(None, call(), st, CFG)
    assert action == Action.BLOCK_CALL and st2.net_locked  # decide löst nicht
    st3 = user_unlock(st2)
    assert not st3.net_locked and st3.egress_denied == 0
    action, _ = decide(None, call(), st3, CFG)
    assert action == Action.PASS
    # nach unlock: erst wieder net_lock denies bis zum nächsten lock
    st4 = GuardianState(turn_tainted=True, egress_denied=0)
    for i in range(1, 4):
        action, st4 = decide_user_answer(False, call(), st4, CFG)
    assert action == Action.NET_LOCK and st4.net_locked


def test_clean_egress_call_no_flag_passes():
    action, st = decide(NOFLAG, call(), CLEAN, CFG)
    assert action == Action.PASS and st == CLEAN
