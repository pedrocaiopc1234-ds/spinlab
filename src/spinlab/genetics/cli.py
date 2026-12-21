"""Interface de experimentos de neuroevolução."""
import argparse
import json
from pathlib import Path
import yaml
from ..environment.game import TournamentConfig
from .evolution import evolve, evaluate_champion

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="spinlab evolve")
    parser.add_argument("--config", default=str(ROOT/"configs/genetic.yaml"))
    parser.add_argument("--directory", default=str(ROOT/"experiments/default"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--generations", type=int)
    parser.add_argument("--population", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--min-games", type=int)
    parser.add_argument("--train-games", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--payouts", type=float, nargs=3)
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for arg, key in (("generations","generations"),("population","population_size"),
                     ("seed","seed"),("device","device"),("min_games","min_games"),
                     ("train_games","train_games"),("workers","workers")):
        if getattr(args,arg) is not None:
            config[key] = getattr(args,arg)
    if not (config["population_size"] >= 2 and 1 <= config["elite"] < config["population_size"]
            and config["generations"] >= 1 and config["min_games"] >= 1
            and config["train_games"] >= 0 and config["extra_games"] >= 0
            and config["threads"] >= 1 and config.get("workers",1) >= 1 and config["tournament_size"] >= 1
            and 0 <= config["mutation_rate"] <= 1 and 0 <= config["crossover_rate"] <= 1):
        parser.error("Configuração de evolução inválida.")
    env = yaml.safe_load((ROOT/"configs/environment.yaml").read_text(encoding="utf-8"))
    env["blind_schedule"] = tuple(map(tuple,env["blind_schedule"]))
    env["payouts"] = tuple(args.payouts or env["payouts"])
    evolve(config,TournamentConfig(**env),args.directory,args.resume)


def evaluate(argv=None):
    parser = argparse.ArgumentParser(prog="spinlab evolve-evaluate")
    parser.add_argument("--model", required=True)
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games deve ser positivo")
    env = yaml.safe_load((ROOT/"configs/environment.yaml").read_text(encoding="utf-8"))
    env["blind_schedule"] = tuple(map(tuple,env["blind_schedule"]))
    env["payouts"] = tuple(env["payouts"])
    print(json.dumps(evaluate_champion(args.model,TournamentConfig(**env),args.games,args.seed,args.device),indent=2))
