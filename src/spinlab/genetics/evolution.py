"""Evolução de arquiteturas com treinamento de pesos e avaliação progressiva."""
from dataclasses import dataclass, field
from pathlib import Path
import csv
import json
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
import torch
from .genome import Genome
from .model import GenomeTransformer
from .agent import GenomeAgent
from .operators import select, crossover, mutate
from .evaluation import opponents, play, metrics


@dataclass
class Individual:
    genome: Genome
    model: GenomeTransformer
    score: float = float("-inf")
    rows: list = field(default_factory=list)
    transfer: list = field(default_factory=list)
    train_seconds: float = 0
    eval_seconds: float = 0


def build(genome, device, parent=None):
    model = GenomeTransformer(genome).to(device)
    transferred = []
    if parent is not None:
        source = parent.model.state_dict()
        target = model.state_dict()
        for key, tensor in target.items():
            if key in source and tensor.shape == source[key].shape:
                target[key] = source[key].detach().to(device).clone()
                transferred.append(key)
        model.load_state_dict(target)
    model.eval()
    return Individual(genome, model, transfer=transferred)


def save(path, generation, population, rng, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generation":generation, "config":config, "rng":rng.getstate(),
        "torch_rng":torch.get_rng_state(), "population":[
            {"genome":i.genome.to_dict(), "model":{k:v.detach().cpu() for k,v in i.model.state_dict().items()},
             "score":i.score, "rows":i.rows, "transfer":i.transfer} for i in population]}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore(path, device):
    # Checkpoints locais são arquivos pickle e devem vir de fonte confiável.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    population = []
    for row in payload["population"]:
        i = build(Genome.from_dict(row["genome"]), device)
        i.model.load_state_dict(row["model"])
        i.score, i.rows, i.transfer = row["score"], row["rows"], row["transfer"]
        population.append(i)
    rng = random.Random()
    rng.setstate(payload["rng"])
    torch.set_rng_state(payload["torch_rng"])
    return payload["generation"], population, rng, payload["config"]


def write_report(directory, generation, population, config):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    scores = [i.score for i in population]
    report = {"generation":generation, "best":max(scores), "mean":statistics.mean(scores),
        "median":statistics.median(scores), "std":statistics.pstdev(scores),
        "diversity":len({i.genome.fingerprint for i in population})/len(population),
        "mutation_rate":config["mutation_rate"], "crossover_rate":config["crossover_rate"],
        "individuals":[{"genome":i.genome.to_dict(), "parameters":i.model.parameter_count(),
            "metrics":metrics(i.rows, config["risk"]), "rows":i.rows, "transferred_tensors":i.transfer,
            "train_seconds":i.train_seconds, "eval_seconds":i.eval_seconds} for i in population]}
    (directory/f"generation_{generation:04d}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    from .analytics import update_charts
    update_charts(directory)
    return report


def _evaluate_job(job):
    """Processo independente para avaliação em CPU."""
    genome, weights, config, seed, seat, pair_seed, index, champion_data = job
    torch.set_num_threads(1)
    model = GenomeTransformer(Genome.from_dict(genome))
    model.load_state_dict(weights)
    model.eval()
    champion = None
    if champion_data:
        champion = GenomeTransformer(Genome.from_dict(champion_data[0]))
        champion.load_state_dict(champion_data[1])
        champion.eval()
    return play(model,config,seed,seat,opponents(pair_seed,index,champion),"cpu")


def evaluate_rows(individual, config, seeds, champion, device, workers):
    if workers <= 1:
        return [play(individual.model,config,seed,j%3,opponents(seed,j,champion,device),device)
                for j,seed in seeds]
    if device != "cpu":
        raise ValueError("Avaliação com workers paralelos exige device cpu.")
    weights = {k:v.detach().cpu() for k,v in individual.model.state_dict().items()}
    champ = None if champion is None else (champion.genome.to_dict(),
        {k:v.detach().cpu() for k,v in champion.state_dict().items()})
    jobs = [(individual.genome.to_dict(),weights,config,seed,j%3,seed,j,champ) for j,seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_evaluate_job,jobs))


def evolve(config, game_config, directory, resume=False, progress=print):
    directory = Path(directory)
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA solicitada, mas indisponível")
    torch.set_num_threads(int(config["threads"]))
    checkpoint = directory/"population.pt"
    if resume:
        generation, population, rng, saved_config = restore(checkpoint, device)
        if any(config[k] != saved_config[k] for k in ("population_size", "seed")):
            raise ValueError("População e seed devem coincidir com o checkpoint")
    else:
        if checkpoint.exists():
            raise ValueError("Experimento já existe. Use --resume ou outro diretório.")
        rng = random.Random(config["seed"])
        torch.manual_seed(config["seed"])
        population = []
        seen = set()
        while len(population)<config["population_size"]:
            genome = Genome.random(rng)
            if genome.fingerprint not in seen:
                seen.add(genome.fingerprint)
                population.append(build(genome, device))
        generation = 0
    while generation < config["generations"]:
        if generation:
            ranked = sorted(population, key=lambda i:i.score, reverse=True)
            children = [build(i.genome, device, i) for i in ranked[:config["elite"]]]
            seen = {i.genome.fingerprint for i in children}
            while len(children)<config["population_size"]:
                a = select(ranked, rng, config["tournament_size"])
                b = select(ranked, rng, config["tournament_size"])
                genome = crossover(a.genome,b.genome,rng) if rng.random()<config["crossover_rate"] else a.genome
                rate = config["mutation_rate"]
                if len(seen)/len(children)<0.8:
                    rate = min(1.0,rate*2)
                genome = mutate(genome,rng,rate)
                for _ in range(20):
                    if genome.fingerprint not in seen:
                        break
                    genome = mutate(genome,rng,max(rate,0.3))
                children.append(build(genome,device,a))
                seen.add(genome.fingerprint)
            population = children
        champion = None
        if generation:
            champion = ranked[0].model
        for i in population:
            optimizer = torch.optim.AdamW(i.model.parameters(), lr=config["learning_rate"])
            started = time.perf_counter()
            for j in range(config["train_games"]):
                seed = config["seed"] + generation*100000 + j
                play(i.model,game_config,seed,j%3,opponents(seed,j,champion,device),device,optimizer,config["entropy"])
            i.train_seconds = time.perf_counter()-started
            i.rows = []
            started = time.perf_counter()
            seeds = [(j,config["seed"]+generation*100000+50000+j) for j in range(config["min_games"])]
            i.rows = evaluate_rows(i,game_config,seeds,champion,device,config.get("workers",1))
            i.score = metrics(i.rows,config["risk"])["fitness"]
            i.eval_seconds = time.perf_counter()-started
        finalists = sorted(population,key=lambda i:i.score,reverse=True)[:max(1,(len(population)+1)//2)]
        for i in finalists:
            started = time.perf_counter()
            seeds = [(j,config["seed"]+generation*100000+50000+j)
                     for j in range(config["min_games"],config["min_games"]+config["extra_games"])]
            i.rows.extend(evaluate_rows(i,game_config,seeds,champion,device,config.get("workers",1)))
            i.score = metrics(i.rows,config["risk"])["fitness"]
            i.eval_seconds += time.perf_counter()-started
        generation += 1
        report = write_report(directory,generation,population,config)
        save(checkpoint,generation,population,rng,config)
        best = max(population,key=lambda i:i.score)
        torch.save({"genome":best.genome.to_dict(),"model":{k:v.detach().cpu() for k,v in best.model.state_dict().items()},
                    "metrics":metrics(best.rows,config["risk"])}, directory/"champion.pt")
        progress(f"Geração {generation} | fitness {report['best']:.3f} | diversidade {report['diversity']:.0%}")
    return population


def load_champion(path, device="cpu"):
    payload = torch.load(path,map_location="cpu",weights_only=False)
    model = GenomeTransformer(Genome.from_dict(payload["genome"])).to(device)
    model.load_state_dict(payload["model"])
    return model.eval()


def evaluate_champion(path, game_config, games, seed, device="cpu"):
    model = load_champion(path,device)
    rows = [play(model,game_config,seed+j,j%3,opponents(seed+j,j,device=device),device)
            for j in range(games)]
    return metrics(rows)
