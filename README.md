<p align="center">
  <img src="figures/banner.svg" alt="PavioLab" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-2a78d6?logo=python&logoColor=white">
  <img alt="LightGBM" src="https://img.shields.io/badge/modelo-LightGBM%20calibrado-1baf7a">
  <img alt="Validação" src="https://img.shields.io/badge/valida%C3%A7%C3%A3o-walk--forward%20%2B%20fora%20da%20amostra-6250d6">
  <img alt="Conta" src="https://img.shields.io/badge/opera%C3%A7%C3%A3o-conta%20demo-eda100">
  <img alt="Status" src="https://img.shields.io/badge/status-pausado-898781">
</p>

<p align="center"><b>Dá para prever a próxima vela de 5 minutos?</b><br>
Pesquisa quantitativa em criptomoedas com dados públicos, validação estatística rigorosa e operação real em conta demo.</p>

> [!NOTE]
> **Resposta curta:** existe um edge **pequeno e real**, não um "segredo" de 80-90%. Fora da amostra, os melhores sinais
> acertam **55-57%** com a entrada 2 s após o fechamento da vela, contra um ponto de equilíbrio de **53,8%**
> (opção digital com payout de 86%). A maioria das ideias testadas **não** sobreviveu à validação, e documentar isso faz parte do resultado.

---

## Sumário
[A ideia](#a-ideia) · [Pipeline](#pipeline) · [Achados](#achados-fora-da-amostra) · [Lógica MiroFish](#a-lógica-mirofish-simulação-de-cenários) ·
[Cofre de conhecimento](#cofre-de-conhecimento-obsidian) · [Operação ao vivo](#operação-ao-vivo-conta-demo) · [O que falhou](#o-que-foi-testado-e-rejeitado) ·
[Estrutura](#estrutura-e-como-reproduzir) · [Créditos](#créditos)

## A ideia

Traders de opções digitais operam velas curtas "no olho", com padrões como exaustão, clímax e martelo. O **PavioLab**
transforma essa intuição em hipóteses testáveis: cada padrão vira uma regra, cada regra é medida em anos de dados e
só vai para a operação o que se sustenta **fora da amostra e com a latência real de entrada**.

| O que este projeto demonstra | Onde |
|---|---|
| Coleta multi-fonte de dados públicos | 5+ anos de velas, velas de 1 s, trade a trade, derivativos, opções (Deribit), notícias |
| Engenharia de features | 191 features: anatomia de velas, regimes, fluxo agressor, índices de derivativos |
| Validação sem vazamento de futuro | walk-forward anual, regra escolhida num período e julgada em outro, testes de truncamento causal |
| Estatística honesta | intervalos de Wilson, correção para múltiplos testes, sinais correlacionados, poder estatístico |
| Gestão de risco | Kelly fracionado, aposta proporcional à força do sinal, Monte Carlo |
| Engenharia de produção | latência, sistema autônomo, análise de causa raiz de incidentes |

## Pipeline

```mermaid
flowchart LR
    A[Dados públicos<br/>Binance · Coinbase · Deribit<br/>notícias · Wikipédia] --> B[Features<br/>velas · regimes · fluxo<br/>derivativos as-of]
    B --> C[Teorias e modelos<br/>~60 regras de reversão<br/>LightGBM calibrado]
    C --> D{Validação<br/>walk-forward<br/>+2 s de latência<br/>escolha ≠ teste}
    D -- passou --> E[Executor<br/>conta demo]
    D -- falhou --> R[Registro de<br/>hipóteses rejeitadas]
    E --> F[Autópsia de cada trade]
    F --> G[(Cofre Obsidian<br/>179 notas)]
    G --> C
    S[Simulação de cenários<br/>e laboratório de papel] --> D
```

## Achados (fora da amostra)

<table>
<tr>
<td width="50%"><img src="figures/01_confluencia.png"><br><b>Confluência.</b> Teoria isolada ≈ empate (54%); com 4+ concordando, 56,8-57,3% nos dois períodos.</td>
<td width="50%"><img src="figures/03_latencia.png"><br><b>Latência manda.</b> Acerto estável até ~10 s; depois cai abaixo do equilíbrio. O primeiro executor entrava 45-90 s atrasado.</td>
</tr>
<tr>
<td><img src="figures/02_horario.png"><br><b>Horário.</b> 12-15 UTC (abertura dos EUA e dados macro) fica abaixo do equilíbrio nos 4 ativos.</td>
<td><img src="figures/04_replay_ajuste_diario.png"><br><b>Ajustar todo dia piora.</b> Com ~150 sinais/dia, o ajuste persegue ruído (±8 pontos).</td>
</tr>
</table>

Mais: **blocos de opções institucionais na Deribit** nos 30 min anteriores derrubam o acerto em ETH (58,6% sem bloco
contra 49,9% com bloco); as três regras de corte juntas levaram o acerto de **54,7% para 56,2%** no período de teste.
Tabelas completas em [`docs/RESULTADOS.md`](docs/RESULTADOS.md).

## A lógica MiroFish: simulação de cenários

O [MiroFish](https://github.com/666ghj/MiroFish) propõe prever acontecimentos simulando um **enxame de agentes** que
"vivem" o cenário antes de ele acontecer. A ideia era ótima para a pergunta do projeto, mas a ferramenta original foi
**descartada** por três motivos medidos: depende de LLM pago e de memória na nuvem (custo diferente de zero), simula
comportamento social e **não recebe velas OHLC** como entrada. Ficou a lógica, reimplementada de forma local e auditável:

| Lógica MiroFish | Implementação no PavioLab | Resultado |
|---|---|---|
| Simular futuros possíveis antes de decidir | `scenario_sim.py`: para cada vela, busca as **300 janelas históricas mais parecidas** (análogos) e olha o que aconteceu depois | sozinha 54,4% (confiança ≥ 0,56); somada ao modelo, +0,7 ponto, **não significativo** |
| Enxame de agentes com estratégias diferentes | `paper_lab_v2.py`: **26 criptos × todas as teorias e variantes** operando em papel, ao vivo, com entrada em +3 s, e um seletor de Thompson escolhendo quem merece capital | ~112 mil sinais: a média por vela fica perto de **50%**; o ganho não vem do enxame, vem da **seleção validada** |
| Aprender com o resultado da simulação | autópsia de cada trade e revisão noturna que suspende teorias que perdem ao vivo | 4 combinações suspensas; vetos que os dados pediram e o histórico negou ficaram registrados |

Lição: simular cenários **confirma** o que os modelos já sabem, mas não acrescenta informação nova quando a entrada é a mesma (velas).

## Cofre de conhecimento (Obsidian)

Todo o raciocínio do projeto vive num cofre do Obsidian: diário por trade, autópsias, estudos, decisões e o que foi
rejeitado. São **179 notas** ligadas entre si.

<table>
<tr>
<td width="50%"><img src="figures/06_cofre_obsidian_grafo.png"><br>Grafo do cofre: o diário ao vivo no centro, ligado a cada trade e autópsia.</td>
<td width="50%"><img src="figures/07_cofre_obsidian_nota.png"><br>Nota de laboratório com a simulação de cenários e a decisão sobre o MiroFish.</td>
</tr>
</table>

## Operação ao vivo (conta demo)

<p align="center"><img src="figures/05_operacao_ao_vivo.png" width="720"></p>

| | |
|---|---|
| Período | 27/11 a 10/12/2026 |
| Trades | **80**, com 47 ganhos (**58,8%**; IC 95% de 47,8% a 68,9%) |
| Resultado | +US$ 12,97 (dinheiro fictício) |
| 2+ teorias concordando | 18/25 (**72%**) |

O intervalo ainda inclui o equilíbrio: o resultado é **compatível** com o edge medido no histórico, mas não o prova.

## O que foi testado e rejeitado

<details>
<summary><b>Ver a lista (tão importante quanto o que funcionou)</b></summary>

| Hipótese | Por que caiu |
|---|---|
| Modelo multiativo (36 moedas) | acerto parecido, menos trades bons (543 x 803 pontos em 2025-26) |
| Ensemble de modelos | 1.453 x 1.476 do modelo sozinho |
| Fluxo trade a trade por segundo | efeitos de 1-2 pontos que trocam de sinal entre treino e teste |
| "Febre" do mercado (Wikipédia, Fear & Greed) | diferenças < 0,8 ponto em 477 mil sinais |
| Ajuste diário com a última semana | cálculo fixo +198 u x ajustes +76 a +173 u |
| Veto de tendência das últimas 12 velas | sinais contra tendência forte são os **melhores** (rejeitado 3 vezes) |
| Prever só com as últimas 50 velas | mesmo nível do modelo principal |
| Martingale com piso fixo | banca parada no piso 5-6 dias por semana na simulação |
| MiroFish original | custo, nuvem e sem entrada OHLC (lógica reimplementada acima) |

</details>

## Estrutura e como reproduzir

```
pipeline/   34 módulos de pesquisa: coleta, features, teorias, modelos, estudos, simulação e banca
analysis/   make_figures.py (gera as figuras a partir de data/)
data/       agregados pequenos e anonimizados (sem dados brutos)
figures/    figuras e capturas deste README
docs/       METODOLOGIA · RESULTADOS · ENGENHARIA_DE_OPERACAO · AVISO
```

```bash
pip install -r requirements.txt
python analysis/make_figures.py          # refaz as figuras
# pipeline completo: baixe os dados com pipeline/fetch_*.py (APIs públicas) e defina LAB_ROOT
```

**Não está incluído, de propósito:** a automação que operava a plataforma (leitura de tela e cliques), dados brutos
(~21 GB) e qualquer credencial. Leia o [aviso de risco](docs/AVISO.md).

## Créditos

**Gabriel Dagostim** ([@gabriel-Dagostim](https://github.com/gabriel-Dagostim)): ideia original, direção da pesquisa,
regras de risco e decisões de produto. Desenvolvimento com apoio de assistentes de IA (Claude e Antigravity) como
ferramentas de engenharia e análise, sempre sob a validação definida acima.

---

<sub><b>English summary.</b> PavioLab is a quantitative research project on 5-minute crypto candle predictability with strict
out-of-sample validation (walk-forward, Wilson intervals, causal truncation tests) and a live paper-money run. Best signals
reach 55-57% directional accuracy at a realistic +2 s entry vs. a 53.8% break-even; most hypotheses were rejected and are
documented. Key lessons: entry latency dominates model choice, signal confluence matters, US-open hours hurt mean
reversion, and daily re-tuning chases noise. © 2026 Gabriel Dagostim.</sub>
