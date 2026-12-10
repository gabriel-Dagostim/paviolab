# Resultados (PavioLab)

Todos os números são **fora da amostra**, com entrada realista (+2 s após o fechamento) salvo quando indicado.
Ponto de equilíbrio: **53,76%**.

## Validados e usados

| Achado | Escolha | Teste | Efeito |
|---|---|---|---|
| Confluência de teorias (por vela) | jun-ago 2026 | set-nov 2026 | 1 teoria 54,0% / 54,2%; 4+ teorias 57,3% / 56,8% |
| Exigir 2+ teorias em BTC e SOL | jun-ago | set-nov | sinal isolado abaixo do equilíbrio nos dois períodos (BTC 53,1% / 53,4%; SOL 50,6% / 52,8%) |
| Bloqueio 12-15 UTC | jun-ago | set-nov | janela 52,5% / 52,2%; fora dela 55,6% / 55,6% |
| Suspender 4 combinações fracas | jun-ago | set-nov | suspensas 54,6% x mantidas 56,2% |
| Efeito combinado das três regras | jun-ago | set-nov | 54,7% → 56,2% por vela-sinal |
| Bloco de opções Deribit nos últimos 30 min (ETH) | 2/3 iniciais de 60 dias | 1/3 final | 58,6% sem bloco x 49,9% com bloco; positivo em 9 de 12 faixas de horário e 7 de 9 semanas |
| Modelo V8B, confiança ≥ 0,56 | walk-forward | 2025-2026 | ~56,5% (ETH/BTC, entrada no fechamento) |
| "Via tardia" (sinais formados nos últimos 50 s) | 24 h ao vivo | replay | 13 de 35 sinais do V8B eram perdidos; acerto desses 62% (amostra pequena) |

## Rejeitados

| Hipótese | Resultado |
|---|---|
| Modelo multiativo (36 moedas) | acerto parecido, menos trades bons; pontuação 2025-26 de 543 x 803 do modelo de 4 ativos |
| Ensemble multiativo + V8B | 1.453 x 1.476 do V8B sozinho (2025-26) |
| Fluxo trade a trade (desequilíbrio 10-300 s, ordens grandes, intensidade) | efeitos de 1-2 pontos que trocam de sinal entre treino e teste |
| Prêmio líquido de calls x puts, vencimentos curtos | fracos e inconsistentes |
| Termômetro de febre diário (Wikipédia, Fear & Greed) | diferenças < 0,8 ponto em 477 mil sinais |
| Ajuste diário com a última semana | cálculo fixo +198 u x ajustes +76 a +173 u (52 dias) |
| Veto "tendência das 12 velas contra a aposta" | os sinais contra tendência forte são os **melhores** (56,4% x 54,3% a favor); rejeitado 3 vezes |
| Prever só com as últimas 50 velas | 52,0% em todas as velas; 55,7% nos 10% mais confiantes: mesmo nível do V8B |
| Filtro de "probabilidade de continuação" (estudo de eventos) | +1,55 ponto com entrada no fechamento, mas só +0,76 em +2 s, e os vetados de ETH ainda lucravam (55,6%) |
| Martingale com piso fixo | mediana da semana travada no piso; aposta em fração do saldo foi superior |
| Reversão em ações americanas (sonda de 60 dias) | só "choque de 2 ATR" teve ganho líquido (+2,8 bps), insuficiente sem validação longa |

## Operação ao vivo (conta demo)

| Grupo | Ganhos / trades | Acerto |
|---|---|---|
| Total | 47 / 80 | 58,8% (IC 95% 47,8-68,9%) |
| 2 ou mais teorias concordando | 18 / 25 | 72% |
| Sinal isolado | 29 / 55 | 52,7% |
| Família do modelo V8B | 28 / 52 | 53,8% |

Leitura: o modelo V8B ao vivo ficou abaixo do histórico (teste binomial contra 55,5%: p = 0,31, não significativo).
A resposta foi reduzir a aposta nele via estimativa combinada (histórico + ao vivo), não desligá-lo com base em 50 trades.

## Lições
1. **Latência é o input mais valioso**: o edge vive nos primeiros ~10 s.
2. **Mais dados de outros ativos não ajudam** quando o comportamento difere (altcoins diluem ETH/BTC).
3. **Ajustar ao passado recente é ajustar ao ruído**.
4. **80-90% de acerto não existe nesse horizonte com dados públicos**; quem promete isso está medindo errado.
5. **Documentar o que falhou** evita repetir testes (o veto de tendência foi pedido três vezes pelos próprios dados ao vivo).
