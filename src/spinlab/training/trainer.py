"""Neural transformer training with sampled counterfactual regret minimization."""
from __future__ import annotations
import csv, random, time
from pathlib import Path

from ..environment.game import Tournament, TournamentConfig
from ..agents.baselines import RandomAgent, PassiveAgent, AggressiveAgent, RuleBasedAgent
from ..agents.cfr_agent import CFRNeuralAgent
from ..agents.neural_agent import NeuralAgent
from ..agents.equity_agent import EquityAgent
from ..models.network import PositionAwareTransformerCFR, torch
from .cfr import SampledCFRTrainer

BASELINES={"random":RandomAgent,"passive":PassiveAgent,"aggressive":AggressiveAgent,"rule":RuleBasedAgent,"equity":EquityAgent}
ARCHITECTURE="position-aware-transformer-cfr-history-icm-v2"

def device_name(): return "cuda" if torch is not None and torch.cuda.is_available() else "cpu"

def save_checkpoint(path,model,optimizer,episodes,seed,config,solver=None,league=None,training_control=None):
    import torch
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"episodes":episodes,
                "seed":seed,"config":config,"architecture":ARCHITECTURE,"version":"1.0.0",
                "algorithm":"sampled-rollout-MCCFR+neural-regret-distillation",
                "cfr_state":solver.state_dict() if solver else None,"league":league or [],
                "training_control":training_control or {}},path)

def _write_rows(path,rows):
    if not rows: return
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with open(path,"w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[-1].keys()))
        writer.writeheader(); writer.writerows(rows)

def load_checkpoint(path,model,optimizer=None):
    import torch
    payload=torch.load(path,map_location="cpu",weights_only=False)
    if payload.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Unsupported checkpoint architecture: {payload.get('architecture')}")
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer"):
        optimizer.load_state_dict(payload["optimizer"])
    return payload

def train(config,game_config,checkpoint="checkpoints/position_aware_transformer_cfr_v2.pt",
          log_path="logs/training_transformer_cfr_v2.csv"):
    import torch
    seed=int(config.get("seed",7)); random.seed(seed); torch.manual_seed(seed)
    device=torch.device(device_name())
    model=PositionAwareTransformerCFR(hidden_dim=int(config.get("hidden_dim",128)),
        hidden_layers=int(config.get("hidden_layers",3)),dropout=float(config.get("dropout",.1)),
        actions=16,heads=int(config.get("attention_heads",4))).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=float(config.get("learning_rate",2e-4)),weight_decay=1e-4)
    solver=SampledCFRTrainer(config,seed)
    start=0
    league=[]; training_control={}
    if Path(checkpoint).exists():
        import torch as torch_module
        payload=torch_module.load(checkpoint,map_location="cpu",weights_only=False)
        if payload.get("architecture")==ARCHITECTURE:
            model.load_state_dict(payload["model"])
            if payload.get("optimizer"): optim.load_state_dict(payload["optimizer"])
            if payload.get("cfr_state"): solver.load_state_dict(payload["cfr_state"])
            league=payload.get("league",[])
            training_control=payload.get("training_control",{})
            start=int(payload.get("episodes",0))
    model.eval()
    target_episodes=config.get("max_total_episodes")
    episodes=max(0,int(target_episodes)-start) if target_episodes is not None else int(config.get("episodes",1000))
    rows=[]
    if Path(log_path).exists():
        with open(log_path,newline="",encoding="utf-8") as f:
            reader=csv.DictReader(f)
            if reader.fieldnames and "capital_roi_pct" in reader.fieldnames:
                rows=list(reader)
    initial_row_count=len(rows)
    t0=time.time()
    checkpoint_every=max(1,int(config.get("checkpoint_every",100)))
    snapshot_every=max(1,int(config.get("league_snapshot_every",100)))
    validation_every=max(0,int(config.get("plateau_eval_every",500)))
    validation_tournaments=max(1,int(config.get("plateau_eval_tournaments",10)))
    validation_seed=int(config.get("plateau_eval_seed",777))
    plateau_patience=max(1,int(config.get("plateau_patience",3)))
    plateau_improvement=float(config.get("plateau_min_improvement",0.01))
    validation_rows=list(training_control.get("evaluations",[]))
    plateau_best=training_control.get("best_paired_delta")
    stale_evaluations=int(training_control.get("stale_evaluations",0))
    stop_reason="max_total_episodes" if target_episodes is not None else "requested_episodes"
    if not league:
        league.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    previous_model=PositionAwareTransformerCFR(hidden_dim=int(config.get("hidden_dim",128)),
        hidden_layers=int(config.get("hidden_layers",3)),dropout=float(config.get("dropout",.1)),
        actions=16,heads=int(config.get("attention_heads",4))).to(device)
    previous_model.eval()
    equity_samples=int(config.get("equity_samples",64))

    def validate(episode):
        nonlocal plateau_best,stale_evaluations
        from ..evaluation.benchmark import evaluate
        rng_state=random.getstate()
        torch_rng_state=torch.get_rng_state()
        try:
            result=evaluate(checkpoint,validation_tournaments,validation_seed,"training_mix",game_config)
        finally:
            random.setstate(rng_state)
            torch.set_rng_state(torch_rng_state)
        score=float(result["paired_payout_delta"])
        improved=plateau_best is None or score>float(plateau_best)+plateau_improvement
        if improved:
            plateau_best=score; stale_evaluations=0
        else:
            stale_evaluations+=1
        validation_rows.append({"episode":episode,"paired_payout_delta":score,
            "paired_delta_ci_low":result["paired_delta_95ci"][0],
            "paired_delta_ci_high":result["paired_delta_95ci"][1],
            "first_place_rate":result["first_place_rate"],
            "capital_roi_pct":result["capital_roi_pct"],"prize_roi_pct":result["prize_roi_pct"],
            "improved":improved,"stale_evaluations":stale_evaluations})
        training_control.update({"best_paired_delta":plateau_best,
            "stale_evaluations":stale_evaluations,"evaluations":validation_rows})
        _write_rows(config.get("validation_log_path","logs/validation_transformer_cfr_v2.csv"),validation_rows)
        save_checkpoint(checkpoint,model,optim,episode,seed,config,solver,league,training_control)
        return stale_evaluations>=plateau_patience

    if validation_every and plateau_best is None and episodes:
        save_checkpoint(checkpoint,model,optim,start,seed,config,solver,league,training_control)
        validate(start)

    completed=start
    for ep in range(start,start+episodes):
        game=Tournament(game_config,seed+ep); seat=ep%3
        previous_model.load_state_dict(league[-1])
        previous_model.eval()
        past_agent=NeuralAgent(previous_model,str(device),deterministic=False)
        equity_agent=EquityAgent(seed+ep*3+991,samples=equity_samples)
        agents=[None,None,None]
        agents[seat]=CFRNeuralAgent(model,solver,str(device),deterministic=False)
        agents[(seat+1)%3]=past_agent
        agents[(seat+2)%3]=equity_agent
        policies=[agent.act for agent in agents]
        while not game.finished:
            game.play_hand(policies)
        result=game.result()
        loss=solver.maybe_train(model,optim,device)
        learner_stack=result["chips"][seat]
        starting_stack=max(1,int(game_config.starting_stack))
        chip_delta=learner_stack-starting_stack
        chip_roi=chip_delta/starting_stack
        payout=float(result["payout_fractions"][seat])
        gross_buyins=payout*game_config.players
        prize_roi=gross_buyins-1.0
        rows.append({"episode":ep+1,"generation":(ep//snapshot_every)+1,
            "previous_model_snapshot_episode":(ep//snapshot_every)*snapshot_every,
            "cfr_iterations":solver.iteration,"regret_examples":len(solver.buffer),
            "train_loss":"" if loss is None else loss,"hands":game.hands,"learner_seat":seat,
            "starting_stack":starting_stack,"final_stack":learner_stack,"chip_delta":chip_delta,
            "capital_roi_pct":100*chip_roi,"payout_fraction":payout,
            "gross_return_buyins":gross_buyins,"prize_roi_pct":100*prize_roi})
        if (ep+1)%snapshot_every==0:
            league.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            league=league[-max(1,int(config.get("league_size",6))):]
        if (ep+1)%checkpoint_every==0:
            completed=ep+1
            save_checkpoint(checkpoint,model,optim,completed,seed,config,solver,league,training_control)
            _write_rows(log_path,rows)
            if validation_every and completed%validation_every==0:
                if validate(completed):
                    stop_reason="learning_plateau"
                    break
    else:
        completed=start+episodes
    save_checkpoint(checkpoint,model,optim,completed,seed,config,solver,league,training_control)
    _write_rows(log_path,rows)
    elapsed=time.time()-t0
    return {"device":str(device),"episodes":completed,"target_episodes":target_episodes,
            "stop_reason":stop_reason,"best_validation_paired_delta":plateau_best,
            "stale_validation_checks":stale_evaluations,"cfr_iterations":solver.iteration,
            "sampled_decisions":solver.decision_count,"regret_examples":len(solver.buffer),
            "updates":sum(bool(row["train_loss"]) for row in rows[initial_row_count:]),
            "seconds":elapsed,"model":model,"metrics":rows[initial_row_count:]}
