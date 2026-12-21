from spinlab.environment.cards import rank_hand
from spinlab.environment.action_space import ActionKind, legal_actions
from spinlab.environment.game import HoldemHand, Tournament, TournamentConfig
from spinlab.agents.baselines import PassiveAgent, RandomAgent

def c(rank,suit=0): return suit*13+rank-2

def test_hand_categories_and_kickers():
    assert rank_hand([c(10),c(11),c(12),c(13),c(14),c(2,1),c(3,1)])[0] == 8
    assert rank_hand([c(9),c(9,1),c(9,2),c(9,3),c(2),c(4),c(5)])[0] == 7
    assert rank_hand([c(3),c(3,1),c(3,2),c(7),c(7,1),c(8),c(9)])[0] == 6
    assert rank_hand([c(14),c(2),c(3),c(4),c(5),c(9),c(10)])[1] == 5

def test_side_pots_and_chip_conservation():
    # Three-way all-in, unequal stacks: total payout must equal total contribution.
    h=HoldemHand([20,40,80],0,1,2,0,__import__('random').Random(4))
    def shove(obs,legal): return next(a for a in legal if a.kind==ActionKind.ALL_IN)
    h.play([shove]*3)
    assert sum(p.stack for p in h.players)==140
    assert sum(h.payouts)==140

def test_fold_awards_pot_and_observation_is_private():
    h=HoldemHand([100,100,100],0,1,2,0,__import__('random').Random(8))
    def fold(obs,legal): return next((a for a in legal if a.kind==ActionKind.FOLD), next(a for a in legal if a.kind==ActionKind.CHECK))
    # The first player might not be facing a bet; check once, then fold where possible.
    def lose(obs,legal): return next((a for a in legal if a.kind==ActionKind.FOLD),next((a for a in legal if a.kind==ActionKind.CALL),legal[0]))
    h.play([lose,lose,lose])
    assert h.done and sum(p.stack for p in h.players)==300
    assert all("opponent_holes" not in h.observe(i) for i in range(3))

def test_tournament_completes_and_conserves_chips():
    cfg=TournamentConfig(starting_stack=100,max_hands=200)
    t=Tournament(cfg,10); agents=[PassiveAgent() for _ in range(3)]
    while not t.finished: t.play_hand([a.act for a in agents])
    assert sum(t.stacks)==300
    assert len(t.result()["places"])==3

def test_legal_actions_include_masked_choices():
    actions=legal_actions(100,0,20,10,30)
    assert ActionKind.FOLD in {a.kind for a in actions}
    assert ActionKind.CALL in {a.kind for a in actions}
    assert ActionKind.RAISE in {a.kind for a in actions}

def test_heads_up_button_posts_small_blind():
    h=HoldemHand([0,100,100],1,5,10,0,__import__('random').Random(3))
    # Seat 1 is the button and is one of two live players.
    _,sb,bb=h._blind_positions()
    assert (sb,bb)==(1,2)

def test_tied_tournament_payouts_are_split():
    t=Tournament(TournamentConfig(),1); t.stacks=[500,500,500]
    assert t.result()["payout_fractions"]==[sum(t.config.payouts)/3]*3
