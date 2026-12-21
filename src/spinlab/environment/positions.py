"""Poker seat labels ordered clockwise from the button."""

_ROLE_ORDER = {
    2: ("BTN/SB", "BB"),
    3: ("BTN", "SB", "BB"),
    4: ("BTN", "SB", "BB", "CO"),
    5: ("BTN", "SB", "BB", "UTG", "CO"),
    6: ("BTN", "SB", "BB", "UTG", "HJ", "CO"),
    7: ("BTN", "SB", "BB", "UTG", "MP", "HJ", "CO"),
    8: ("BTN", "SB", "BB", "UTG", "UTG+1", "MP", "HJ", "CO"),
    9: ("BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "MP", "HJ", "CO"),
    10: ("BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "MP", "MP+1", "HJ", "CO"),
}


def seat_positions(button: int, seats) -> dict[int, str]:
    """Return each participating seat's role, clockwise from ``button``."""
    seats = set(seats)
    if not seats:
        return {}
    if button not in seats:
        raise ValueError("The button must belong to a participating seat")
    ordered = []
    seat_count = max(seats) + 1
    cursor = button
    while len(ordered) < len(seats):
        if cursor in seats:
            ordered.append(cursor)
        cursor = (cursor + 1) % seat_count
    roles = _ROLE_ORDER.get(len(ordered))
    if roles is None:
        count = len(ordered)
        early_count = count - 4
        early = ["UTG", "UTG+1", "UTG+2", "MP", "MP+1", "MP+2", "MP+3"][:early_count]
        roles = ("BTN", "SB", "BB", *early, "HJ", "CO")
    return dict(zip(ordered, roles))
