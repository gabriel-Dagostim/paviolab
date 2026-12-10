# Engenharia de operação (sistema autônomo)

A parte de execução (operar a plataforma pela interface gráfica) **não está publicada**. Este documento descreve a
arquitetura e as lições de engenharia, que valem para qualquer sistema de dados em tempo real.

## Arquitetura
- **Executor**: a cada vela de 5 min, pré-sinal 50 s antes do fechamento (vela parcial), preparo da tela, confirmação na
  vela fechada via WebSocket e entrada em ~1,5-2 s. Uma posição por vez.
- **Gestor de banca**: fração do saldo pela força do sinal, stop diário, marcos que só sobem.
- **Autópsia**: após cada trade, caminho de 1 s, máximo a favor e contra, fluxo agressor, movimento do BTC e "o que
  teria previsto" (alimenta novas hipóteses, que só entram após validação histórica).
- **Vigia**: mantém executor, coletores e app vivos; detecta tela travada; relatório diário; revisão automática que
  suspende combinações que perdem ao vivo com significância.
- **Guardião**: tarefa agendada que religa o vigia se ele morrer ou travar.

## Incidentes e causas raiz (o que aprendi)

| Sintoma | Causa raiz | Correção |
|---|---|---|
| Sistema parado 9 dias | vigia travou esperando um pipe herdado pelo processo neto; PC reiniciou por atualização e nada religou | saída para DEVNULL; guardião agendado; sinal de vida do próprio vigia |
| Falhas em todas as velas após reabrir o app | identificador de janela fixo no código; cada reabertura gera um novo | buscar o identificador atual a cada comando |
| Tela "congelada" após cada trade | versão nova do app troca os botões por "Nova opção" ao expirar | detectar o botão por OCR e clicar antes do preparo |
| Trade "não verificado" | histórico do app não listava o trade | liquidar pela variação do saldo (uma posição por vez) |
| Ordem não aceita registrada como empate | app sem cotação; payout ausente não era tratado | payout ausente aborta o clique; saldo inalterado = não executado |
| Robô disputando o mouse com o usuário | entrada sintética com o PC em uso | pausar se houve teclado/mouse no último minuto |

Lição geral: **todo estado externo muda** (identificadores, versões de app, sessões). Medir, registrar evidências
(capturas com horário) e corrigir a causa raiz, não o sintoma.
