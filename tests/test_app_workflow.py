import pytest

from app.workflow import ACTIONS, ALLOWED_FROM, STEPS, IllegalTransition, State, can, require

LEGAL = {
    ("parse", State.DRAFT_INPUT), ("parse", State.PARSED),
    ("confirm", State.PARSED),
    ("draft", State.CONFIRMED), ("draft", State.SCHEDULE_DRAFTED),
    ("approve", State.SCHEDULE_DRAFTED),
    ("publish", State.APPROVED),
    *(("cancel", s) for s in State if s != State.CANCELLED),
    ("reset", State.CANCELLED), ("reset", State.PUBLISHED),
}


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("state", list(State))
def test_transition_table_is_exactly_as_specified(action, state):
    if (action, state) in LEGAL:
        require(state, action)
        assert can(state, action)
    else:
        with pytest.raises(IllegalTransition):
            require(state, action)
        assert not can(state, action)


@pytest.mark.parametrize("state", [s for s in State if s != State.APPROVED])
def test_publish_is_only_possible_from_approved(state):
    with pytest.raises(IllegalTransition):
        require(state, "publish")


def test_no_shortcut_skips_a_step():
    # Each forward action starts only from the step right before its target
    # (or re-does the current step), so the order cannot be skipped.
    forward = ["parse", "confirm", "draft", "approve", "publish"]
    for index, action in enumerate(forward):
        allowed_forward = ALLOWED_FROM[action] & set(STEPS)
        assert max(STEPS.index(s) for s in allowed_forward) <= index + 1
        assert STEPS[index] in allowed_forward or STEPS[index + 1] in allowed_forward


def test_unknown_action_is_illegal():
    with pytest.raises(IllegalTransition):
        require(State.APPROVED, "publish_now")
