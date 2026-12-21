import argparse, json, sys
from pathlib import Path
import yaml
from .environment.game import TournamentConfig,Tournament
from .agents.baselines import RandomAgent,PassiveAgent,AggressiveAgent,RuleBasedAgent
from .agents.neural_agent import NeuralAgent, SearchNeuralAgent
from .models.network import PositionAwareTransformerCFR
from .training.trainer import train,device_name
from .training.trainer import load_checkpoint
from .evaluation.benchmark import evaluate
from .environment.cards import card_name

def read_yaml(path):
    with open(path,encoding="utf-8") as f: return yaml.safe_load(f)

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("evolve", "evolve-evaluate"):
        from .genetics import cli as genetic_cli
        return (genetic_cli.main if argv[0]=="evolve" else genetic_cli.evaluate)(argv[1:])
    p=argparse.ArgumentParser(prog="spinlab",description="SpinLab 3-max Spin & Go research baseline")
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("play","human","train","evaluate","config","checkpoints"):
        q=sub.add_parser(name)
        if name=="play": q.add_argument("--seed",type=int,default=7)
        if name=="human":
            q.add_argument("--model",default=None,help="Checkpoint path; defaults to checkpoints/position_aware_transformer_cfr_v2.pt")
            q.add_argument("--seed",type=int,default=None)
        if name=="train": q.add_argument("--resume",action="store_true")
        if name=="evaluate": q.add_argument("--model"); q.add_argument("--tournaments",type=int,default=100); q.add_argument("--baseline",choices=["random","passive","aggressive","rule","equity","training_mix","all"],default="rule"); q.add_argument("--seed",type=int,default=123)
        if name=="config": q.add_argument("--section",choices=["environment","model","training","evaluation"],default="environment")
    args=p.parse_args(argv); base=Path(__file__).resolve().parents[2]; cfgdir=base/"configs"
    env=read_yaml(cfgdir/"environment.yaml"); game=TournamentConfig(**{**env,"blind_schedule":tuple(tuple(x) for x in env["blind_schedule"]),"payouts":tuple(env["payouts"])})
    if args.command=="config": print(yaml.safe_dump(read_yaml(cfgdir/f"{args.section}.yaml"),sort_keys=False)); return
    if args.command=="checkpoints":
        for f in sorted((base/"checkpoints").glob("*.pt")): print(f.name, f.stat().st_size,"bytes")
        return
    if args.command=="play":
        agents=[RuleBasedAgent(),PassiveAgent(),RandomAgent(args.seed)]; game_run=Tournament(game,args.seed)
        while not game_run.finished:
            game_run.play_hand([a.act for a in agents])
        print(json.dumps({"result":game_run.result(),"last_hand":game_run.history[-1]},indent=2,default=str)); return
    if args.command=="human":
        import random
        checkpoint=Path(args.model) if args.model else base/"checkpoints/position_aware_transformer_cfr_v2.pt"
        if not checkpoint.is_absolute(): checkpoint=base/checkpoint
        if not checkpoint.exists(): raise SystemExit(f"Checkpoint não encontrado: {checkpoint}. Treine primeiro com `python -m spinlab.cli train`.")
        model=PositionAwareTransformerCFR(); payload=load_checkpoint(checkpoint,model); model.eval()
        neural=[SearchNeuralAgent(model,device="cpu",deterministic=True) for _ in range(2)]
        rng=random.Random(args.seed); game_run=Tournament(game,args.seed)
        print(f"SpinLab: você contra duas cópias da rede (checkpoint com {payload.get('episodes',0)} episódios).")
        print("Ações são mostradas apenas quando é sua vez. Digite o número da ação; Ctrl+C encerra.\n")
        def human_action(obs,legal):
            board=" ".join(card_name(c) for c in obs["board"]) or "(vazio)"
            hole=" ".join(card_name(c) for c in obs["hole"])
            print(f"\nSua mão: {hole} | Mesa: {board} | Street: {obs['street']}")
            print(f"Pote: {obs['pot']} | Stack: {obs['stack']} | Para pagar: {obs['to_call']} | Ação mínima: {obs['min_raise']}")
            for n,action in enumerate(legal,1): print(f"  {n}. {action}")
            while True:
                try: answer=input("Sua decisão> ").strip()
                except EOFError: raise KeyboardInterrupt
                if answer.isdigit() and 1<=int(answer)<=len(legal): return legal[int(answer)-1]
                print(f"Escolha um número entre 1 e {len(legal)}.")
        def ai_policy(agent,seat):
            def act(obs,legal):
                choice=agent.act(obs,legal)
                print(f"Adversário {seat}: {choice}")
                return choice
            act.agent = agent
            return act
        policies=[human_action,ai_policy(neural[0],1),ai_policy(neural[1],2)]
        try:
            while not game_run.finished:
                row=game_run.play_hand(policies)
                print(f"Mão {row['hand']} encerrada | board={' '.join(row['board']) or '(sem showdown)'} | stacks={row['stacks_after']}\n")
            result=game_run.result(); place=result["places"].index(0)+1
            print(f"Torneio encerrado: você ficou em {place}º lugar; chips={result['chips'][0]}, prêmio={result['payout_fractions'][0]:.1%}.")
        except KeyboardInterrupt: print("\nPartida interrompida.")
        return
    if args.command=="train":
        tr=read_yaml(cfgdir/"training.yaml"); m=read_yaml(cfgdir/"model.yaml"); tr.update(m)
        result=train(tr,game,base/"checkpoints/position_aware_transformer_cfr_v2.pt",base/"logs/training_transformer_cfr_v2.csv")
        print(json.dumps({k:v for k,v in result.items() if k not in ("model","metrics")},indent=2)); return
    if args.command=="evaluate": print(json.dumps(evaluate(args.model,args.tournaments,args.seed,args.baseline,game),indent=2)); return

if __name__=="__main__": main()
