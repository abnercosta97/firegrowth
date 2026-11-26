# Dois experimentos sobre expansão observada de eventos de fogo — CAP-408-3

| Estudo | População e contraste | Tabelas |
|---|---|---|
| Abner Costa | Brasil, Ridge histórico versus histórico + MERGE/SAMeT nas mesmas referências com meteorologia completa (BR-30) | `metrics.csv`, `paired_event_bootstrap.csv`, `abner_alvo.csv`, `baselines_common_keys.csv` |
| Pedro Lagden | Teste MATOPIBA, CART treinada no Brasil versus CART treinada no MATOPIBA (BR-07; checagem BR-08) | `independent_metrics.csv`, `independent_paired_comparisons.csv`, `pedro_alvo.csv` |

Os arquivos `*_alvo.csv` descrevem alvos por referência no teste: quantis 0,50/0,90/0,99; a última coluna é a média, entre eventos, do MAE do comparador zero. `baselines_common_keys.csv` traz zero, última taxa e média móvel recalculados exatamente nas chaves comuns A/B. Não misturar os denominadores dos dois estudos. As tabelas são agregadas e não contêm geometrias nem identificadores de eventos.

**Dados:** [Brasil v1.0.0](https://huggingface.co/datasets/abnercosta97/brazil-fire-events-2025-2026/tree/v1.0.0), [MATOPIBA v1.0.0](https://huggingface.co/datasets/abnercosta97/matopiba-fire-events/tree/v1.0.0). Abrir os manifestos dos releases e verificar hashes antes do processamento. Meteorologia: [catálogo STAC do INPE](https://data.inpe.br/docs/stac/), coleções `prec_merge_daily-1` e `samet_daily-1`. O catálogo é dinâmico; o snapshot local usado no experimento não é uma versão pública garantida dos rasters.

**Ambiente:** na raiz do código, `uv sync --locked --extra meteorology`; usar `uv run firegrowth --help` e os arquivos `configs/*v0.2.3.yaml` para o benchmark histórico. Os scripts `br05`, `br07` e `br08_reproduce` reconciliam os catálogos, avaliam o teste e recalculam as métricas, respectivamente. Para o experimento M1: inventário e snapshot (`br09`/`br10`), associação e cobertura (`br11`/`br12`), consolidação e auditoria (`br15`/`br16`), chaves comuns (`br17`), comparação Ridge (`br18`). Cada script fornece argumentos via `--help`. Os caminhos dos derivados devem ser fornecidos pelo usuário. Conferência das tabelas: neste diretório executar `sha256sum -c SHA256SUMS`.

**Proveniência M1** (SHA-256): associação BR-23 `32628d9d813405b05db48d43172d41668b7a8a4dd649488c561e0c18fac5b71c`; manifesto das chaves BR-29 `10218bfa237b487dd576c14c89a272c7d8af3d6186bb3ed19fffdebd194fe396`; relatório BR-30 `d746ffd17b3720f21b5d9c058a25690082db5d60edde2bd50ac27a5c92534e0c`. A replicação exata da extração depende dos bytes arquivados e das divergências de checksum registradas, não apenas das URLs atuais. Os resultados não medem desempenho prospectivo.
