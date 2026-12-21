# SpinLab

Ensaio de estudo sobre **aprendizado por reforço** e neuroevolução aplicado ao Texas Hold'em No Limit em torneios Spin & Go de três jogadores. O projeto é experimental. Os resultados disponíveis não demonstram que os agentes superem jogadores humanos.

## Visão geral

O simulador executa torneios com blinds, ante, rodízio de posições, eliminação, showdown, potes paralelos e premiação configurável. Os agentes recebem suas cartas e informações públicas. A política neural escolhe entre ações legais com tamanhos discretos de aposta.

Há dois caminhos de treinamento. O primeiro usa um Transformer de arquitetura fixa com amostragem de arrependimentos inspirada em CFR+. O segundo evolui a arquitetura do Transformer por algoritmo genético e adapta seus pesos por gradiente de política usando o retorno do torneio. Ambos são baselines de pesquisa.

## Instalação

Use Python 3.11 ou superior. Em PowerShell, na pasta do projeto

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
spinlab play --seed 7
```

PyTorch, NumPy e PyYAML são dependências de execução. Para CUDA, instale uma versão de PyTorch compatível com seu hardware conforme a documentação oficial. O projeto também funciona em CPU.

## Neuroevolução

```powershell
spinlab evolve --population 4 --generations 3 --device cpu --directory experiments/estudo
spinlab evolve --population 4 --generations 5 --device cpu --directory experiments/estudo --resume
spinlab evolve-evaluate --model experiments/estudo/champion.pt --games 30 --seed 123
```

A configuração padrão está em `configs/genetic.yaml`. Use `--config`, `--seed`, `--train-games`, `--min-games`, `--workers` e `--payouts 0.7 0.3 0` para variar experimentos. Workers paralelos de avaliação exigem CPU. Com GPU, use um worker. Os diretórios de experimentos são locais e ficam fora do Git.

O genoma define dimensão, profundidade, heads de atenção, multiplicador da rede feed-forward, dropout, normalização, ativação, pooling, embeddings, tamanho do histórico e profundidade das cabeças de política e valor. O construtor valida a divisibilidade entre dimensão e heads. A seleção por torneio, o elitismo, o cruzamento e a mutação produzem novas arquiteturas. Tensores de mesmo nome e formato são transferidos do primeiro pai e registrados no relatório.

O modelo transforma cartas privadas e comunitárias em tokens, projeta posição, fichas e contexto em tokens adicionais e representa as últimas decisões públicas em ordem temporal. O Transformer produz logits mascarados e uma estimativa de valor. O treinamento usa REINFORCE com baseline de valor, bônus de entropia e retorno terminal de premiação. Os adversários incluem políticas aleatória, passiva, agressiva, heurística e o campeão anterior quando disponível.

## Avaliação e arquivos

Cada candidato começa com `min_games` torneios. A metade mais bem colocada recebe `extra_games` partidas adicionais. Seeds e assentos são compartilhados entre candidatos da mesma geração. O fitness é o ROI médio menos uma penalidade proporcional ao erro padrão. Com amostras pequenas, essa estimativa é muito instável. O ROI usa três entradas e a fração do prêmio recebida, sem taxas de entrada adicionais.

Cada geração grava um relatório JSON com genomas, parâmetros, métricas por assento e adversário, partidas, tempos e transferência. `population.pt` permite retomar o experimento e `champion.pt` guarda o melhor indivíduo da geração. `summary.csv` e os gráficos SVG mostram fitness, diversidade e quantidade de parâmetros. Carregue apenas checkpoints de origem confiável.

## Treinamento CFR e jogo

```powershell
spinlab train
spinlab evaluate --model checkpoints/position_aware_transformer_cfr_v2.pt --tournaments 100 --baseline all
spinlab human --model checkpoints/position_aware_transformer_cfr_v2.pt
python -m spinlab.gui
```

O jogo humano e a interface gráfica usam o checkpoint do caminho CFR. Treine esse modelo antes de abrir a interface. `SpinLab.spec` permite gerar um executável Windows com PyInstaller após o treinamento. Pesos, executáveis, caches e logs locais são excluídos do Git.

## Organização

- `src/spinlab/environment` contém cartas, regras, ações e torneios.
- `src/spinlab/models` contém a representação das observações e o Transformer original.
- `src/spinlab/genetics` contém genomas, construtor, operadores, treinamento, avaliação e relatórios.
- `src/spinlab/agents` contém agentes de referência e políticas neurais.
- `src/spinlab/training` contém o treinamento por CFR amostrado.
- `configs` reúne configurações de torneio e treinamento.
- `tests` reúne testes automatizados.

## Validação e limites

```powershell
python -m pytest -q
spinlab evolve --population 2 --generations 2 --train-games 1 --min-games 1 --device cpu --directory experiments/smoke
```

O simulador é próprio e ainda não foi validado de forma independente contra uma implementação completa de regras de torneio. O treinamento CFR é uma aproximação amostrada. A avaliação evolutiva usa amostras pequenas por padrão, e a seleção progressiva introduz viés de seleção. Para comparar arquiteturas, use mais torneios, seeds independentes, premiações variadas e avaliação fora das gerações de seleção. Os checkpoints de estudo não são distribuídos neste repositório.

As fichas gráficas são creditadas em `assets/CREDITS.txt`.
