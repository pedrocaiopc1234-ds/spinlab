"""Seat-balanced paired tournament evaluation with uncertainty intervals."""
import math
import random
from ..environment.game import Tournament
from ..agents.neural_agent import SearchNeuralAgent, NeuralAgent
from ..agents.equity_agent import EquityAgent
from ..models.network import PositionAwareTransformerCFR
from ..training.trainer import load_checkpoint,BASELINES

def evaluate(model_path=None,tournaments=100,seed=123,baseline="rule",game_config=None):
    if game_config is None:
        from ..environment.game import TournamentConfig
        game_config=TournamentConfig()
    model=None
    payload=None
    if model_path:
        model=PositionAwareTransformerCFR(); payload=load_checkpoint(model_path,model); model.eval()
    previous_model=None
    if baseline=="training_mix" and not payload:
        raise ValueError("A comparação com a geração anterior exige --model.")
    if baseline=="training_mix" and payload:
        snapshots=payload.get("league",[])
        if snapshots:
            previous_model=PositionAwareTransformerCFR()
            interval=max(1,int(payload.get("config",{}).get("league_snapshot_every",100)))
            index=-2 if len(snapshots)>1 and payload.get("episodes",0)%interval==0 else -1
            previous_model.load_state_dict(snapshots[index])
            previous_model.eval()
        else:
            raise ValueError("O checkpoint não contém snapshot de uma geração anterior.")
    random.seed(seed)
    suite=(list(BASELINES)+(["training_mix"] if payload else [])) if baseline=="all" else [baseline]
    reports={}
    for opponent in suite:
        places=[0,0,0]; chips=hands=payout_total=0; deltas=[]; capital_returns=[]; prize_returns=[]
        for n in range(tournaments):
            for seat in range(3):
                game=Tournament(game_config,seed+n)
                if opponent=="training_mix":
                    agents=[None,None,None]
                    agents[seat]=SearchNeuralAgent(model,deterministic=True)
                    agents[(seat+1)%3]=NeuralAgent(previous_model,deterministic=True)
                    agents[(seat+2)%3]=EquityAgent(seed+30000+n*3+seat)
                else:
                    agents=[BASELINES[opponent](seed+10000+n*9+j) for j in range(3)]
                    agents[seat]=SearchNeuralAgent(model,deterministic=True) if model else BASELINES[opponent](seed+20000+n*3+seat)
                while not game.finished:
                    game.play_hand([a.act for a in agents])
                result=game.result(); place=result["places"].index(seat)
                places[place]+=1; chips+=result["chips"][seat]; hands+=result["hands"]
                payout_total+=result["payout_fractions"][seat]
                start_stack=max(1,game_config.starting_stack)
                capital_returns.append((result["chips"][seat]-start_stack)/start_stack)
                prize_returns.append(result["payout_fractions"][seat]*game_config.players-1.0)
                delta=result["payout_fractions"][seat]-sum(result["payout_fractions"][j] for j in range(3) if j!=seat)/2
                deltas.append(delta)
        count=len(deltas); mean=sum(deltas)/max(1,count)
        variance=sum((v-mean)**2 for v in deltas)/max(1,count-1)
        margin=1.96*math.sqrt(variance/max(1,count))
        capital_mean=sum(capital_returns)/max(1,count)
        capital_var=sum((v-capital_mean)**2 for v in capital_returns)/max(1,count-1)
        capital_margin=1.96*math.sqrt(capital_var/max(1,count))
        prize_mean=sum(prize_returns)/max(1,count)
        prize_var=sum((v-prize_mean)**2 for v in prize_returns)/max(1,count-1)
        prize_margin=1.96*math.sqrt(prize_var/max(1,count))
        p=places[0]/max(1,count); se=math.sqrt(p*(1-p)/max(1,count))
        reports[opponent]={"tournaments":count,"places":places,"first_place_rate":p,
            "first_place_95ci":[max(0,p-1.96*se),min(1,p+1.96*se)],
            "mean_payout_fraction":payout_total/max(1,count),
            "paired_payout_delta":mean,"paired_delta_95ci":[mean-margin,mean+margin],
            "mean_final_chips":chips/max(1,count),"mean_chip_delta":sum(v*game_config.starting_stack for v in capital_returns)/max(1,count),
            "capital_roi_pct":100*capital_mean,"capital_roi_95ci_pct":[100*(capital_mean-capital_margin),100*(capital_mean+capital_margin)],
            "gross_return_buyins":prize_mean+1.0,"prize_roi_pct":100*prize_mean,
            "prize_roi_95ci_pct":[100*(prize_mean-prize_margin),100*(prize_mean+prize_margin)],
            "mean_hands":hands/max(1,count)}
    return reports if baseline=="all" else reports[baseline]
