"""Exact seven-card hand ranking by evaluating all 21 five-card subsets."""
from itertools import combinations
from collections import Counter

RANKS = "23456789TJQKA"
SUITS = "cdhs"

def card_name(card: int) -> str:
    return RANKS[card % 13] + SUITS[card // 13]

def rank_five(cards: tuple[int, ...]) -> tuple[int, ...]:
    ranks = sorted((c % 13 + 2 for c in cards), reverse=True)
    counts = Counter(ranks)
    groups = sorted(((n, r) for r, n in counts.items()), reverse=True)
    flush = len({c // 13 for c in cards}) == 1
    unique = sorted(set(ranks), reverse=True)
    straight = 0
    if len(unique) == 5:
        if unique[0] - unique[-1] == 4:
            straight = unique[0]
        elif unique == [14, 5, 4, 3, 2]:
            straight = 5
    if flush and straight: return (8, straight)
    if groups[0][0] == 4: return (7, groups[0][1], groups[1][1])
    if [g[0] for g in groups] == [3, 2]: return (6, groups[0][1], groups[1][1])
    if flush: return (5, *ranks)
    if straight: return (4, straight)
    if groups[0][0] == 3: return (3, groups[0][1], *sorted((r for r in ranks if r != groups[0][1]), reverse=True))
    pairs = sorted((r for r, n in counts.items() if n == 2), reverse=True)
    if len(pairs) == 2: return (2, pairs[0], pairs[1], next(r for r, n in counts.items() if n == 1))
    if len(pairs) == 1: return (1, pairs[0], *sorted((r for r in ranks if r != pairs[0]), reverse=True))
    return (0, *ranks)

def rank_hand(cards: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if len(cards) < 5: raise ValueError("A Hold'em hand rank requires at least five cards")
    return max(rank_five(combo) for combo in combinations(cards, 5))
