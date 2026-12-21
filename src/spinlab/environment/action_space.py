from dataclasses import dataclass
from enum import Enum

class ActionKind(str, Enum):
    FOLD="fold"; CHECK="check"; CALL="call"; BET="bet"; RAISE="raise"; ALL_IN="all_in"

@dataclass(frozen=True)
class Action:
    kind: ActionKind
    amount: int = 0  # total contribution to this betting round

    def __str__(self): return f"{self.kind.value}:{self.amount}" if self.amount else self.kind.value

def legal_actions(stack: int, street_bet: int, current_bet: int, min_raise: int, pot: int) -> list[Action]:
    to_call = max(0, current_bet - street_bet)
    actions = []
    if to_call: actions.append(Action(ActionKind.FOLD))
    else: actions.append(Action(ActionKind.CHECK))
    if to_call and stack > 0: actions.append(Action(ActionKind.CALL, street_bet + min(stack, to_call)))
    elif not to_call and current_bet == 0 and stack > 0:
        for fraction in (0.5, 1.0, 1.5, None):
            wager = min_raise if fraction is None else max(min_raise, round(pot * fraction))
            if wager <= stack: actions.append(Action(ActionKind.BET, street_bet + wager))
    if current_bet > 0 and stack > to_call:
        minimum = current_bet + max(min_raise, 1)
        for fraction in (0.5, 1.0, 1.5, None):
            target = minimum if fraction is None else max(minimum, current_bet + round((pot + to_call) * fraction))
            if target <= street_bet + stack and target > current_bet:
                actions.append(Action(ActionKind.RAISE, target))
    if stack > 0:
        actions.append(Action(ActionKind.ALL_IN, street_bet + stack))
    # stable dedupe
    return list(dict.fromkeys(actions))
