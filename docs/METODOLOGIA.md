# Metodologia (PavioLab)

## Pergunta
Em velas de 5 minutos de criptomoedas (BTC, ETH, SOL, XRP), é possível prever a direção da **próxima** vela com acerto
acima do ponto de equilíbrio de uma opção digital (payout de 86%: 1 / 1,86 = **53,76%**)?

## Dados (todos públicos e gratuitos)

| Fonte | Conteúdo | Uso |
|---|---|---|
| Binance (data.binance.vision e API) | velas de 5 min desde 2017 (8 criptos) e 5 anos de ~60 moedas; velas de 1 s jun-nov/2026; aggTrades | alvo, features, simulação de latência |
| Binance Futures | open interest, long/short, funding, prêmio, basis | índices de derivativos |
| Coinbase | velas de 5 min | prêmio Coinbase x Binance |
| Deribit (history API) | ~700 mil negócios de opções em 60 dias, DVOL | fluxo de opções, blocos institucionais |
| Wikipédia, Fear & Greed | atenção do público e humor diário | termômetro de "febre" |
| RSS, Google News, GDELT, canais públicos de Telegram | manchetes multi-país, baleias | monitor de notícias (modo registro) |

Coletores: `fetch_max_history.py`, `fetch_5y_multi.py`, `fetch_aggtrades.py`, `fetch_deribit_options.py`,
`live_indices.py`, `collect_news_whales.py`, `collect_live_l2.py`.

## Features
- **Base e anatomia** (`features.py`, `train_model.py`): retornos em ATR, corpo, pavios, sequências, Bandas de Bollinger, RSI, ADX.
- **Doutrina de velas** (`doctrine.py`): gatilhos de exaustão e clímax (CLIMAX, EXHAUST, PIN, ENGULF, BB_PULLBACK).
- **Teorias de reversão** (`theories_antigravity.py`, `theories_sim10.py`): ~60 regras em janelas de 10-50 velas.
- **Bloco A** (`features_v8.py`): fase do quarto de hora, volume relativo por hora, Amihud, saltos, autocorrelação, variance ratio, Heikin-Ashi, MFI, Keltner, Donchian, OBV.
- **Bloco B** (`features_v8.py`): prêmio Coinbase, basis do perpétuo, funding, métricas de OI e DVOL, **sempre com o valor conhecido no instante do sinal** (as-of).

## Modelos
- LightGBM com calibração de Platt (`train_model_v8.py`, `retrain_v8b.py`). O "V8B" (velas + literatura + índices) foi o modelo principal.
- Multiativo com 36 moedas e 7,2 milhões de velas (`train_model_v9_multi.py`) e ensemble (`eval_ensemble.py`): comparados nas **mesmas velas**; não promovidos.

## Simulação (lógica inspirada no MiroFish)
- `scenario_sim.py`: análogos históricos, ou seja, as 300 janelas mais parecidas com a atual e o que aconteceu depois delas.
- `paper_lab_v2.py` + `theory_variants.py`: laboratório de papel ao vivo com 26 criptos, todas as teorias e variantes de
  parâmetros, entrada em +3 s e seletor de Thompson; placar agregado por vela (para não contar 26 vezes o mesmo movimento).
- `rule_miner.py`: minerador de ~40 mil pares de indicadores, com regras escolhidas em 2019-2023 e testadas em 2024-2026.

## Validação (o coração do projeto)
1. **Walk-forward anual**: treina com tudo antes do ano Y, testa em Y (2021-2026). Limiar de confiança escolhido só na calibração.
2. **Regra escolhida num período, julgada em outro**: ex. jun-ago escolhe, set-nov testa (`wl_latency_audit.py`).
3. **Latência realista**: entrada medida com velas de 1 s em +0, +2, +5 ... +90 s; o "acerto no fechamento exato" superestima.
4. **Opção digital**: empate conta como derrota.
5. **Incerteza**: intervalos de Wilson; Benjamini-Hochberg em buscas com muitas hipóteses; sinais simultâneos em vários
   ativos tratados como correlacionados (estatística por vela, não por trade).
6. **Causalidade**: testes que truncam os dados no instante t e alteram o futuro; a previsão em t não pode mudar.
7. **Replay sem olhar o futuro** (`replay_online.py`): cada dia é testado com ajustes escolhidos só com dias anteriores.

## Banca
`bankroll.py`: aposta como fração do saldo pela força do sinal (critério de Kelly fracionado), stop diário em -15% e
marcos de proteção que só sobem. Simulação de Monte Carlo de 7 dias comparou Martingale, aposta fixa e fração do saldo:
o Martingale com piso fixo deixava a banca parada no piso de 5 a 6 dias por semana.
