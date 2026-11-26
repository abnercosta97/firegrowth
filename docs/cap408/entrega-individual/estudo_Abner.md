# Estudo de apoio — Abner Costa (apresentação de 12 slides, ≈12 min + 8 min de discussão)

> **Para estudar antes de apresentar.** Este arquivo detalha todo o processo que produzimos na linha
> meteorológica (M1) do benchmark Firegrowth, com números, motivos e referências. Cada seção marca a qual
> slide ela dá suporte. Não leia literalmente no palanque — use como banco de respostas.

## Slide 1–2 — Pergunta, hipótese e por que o desenho é A/B

**Pergunta científica (frase de abertura):** para um evento de fogo **já observado** no Brasil, cujas frentes
formam uma geometria acumulada até a data `t`, dois resumos meteorológicos — chuva acumulada nos três dias
anteriores (MERGE) e média da temperatura máxima dos mesmos três dias (SAMeT), ponderados espacialmente sobre
essa geometria — reduzem o erro de previsão da **expansão observada** em `t+1`?

- O alvo não é "choverá/arderá"; é **quanto a área registrada cresce por dia** quando o catálogo volta a
  detectar o evento. Pergunta estreita, mensurável, com linha de base honesta.
- **Hipótese pré-declarada** (plano M1, dias 7–9): `G = MAE_evento(A) − MAE_evento(B)`; `G > 0` com IC95%
  acima de zero favorece B (com meteo). Se cruzar zero: inconclusivo. Se negativo: A vence.
- **Por que A e B reajustados nas mesmas chaves?** Se B fosse comparado com o A do conjunto inteiro, a
  diferença embutiria a mudança de população (as ~2% de chaves perdidas por Tmax incompleta) em vez de medir
  o efeito do atributo. Essa exigência está no plano (seção 5) e foi cumprida: 30.472 chaves de treino,
  20.386 de validação e 55.609 de teste idênticas para os dois.
- Resultado da vez: **todos os ICs de `G` abaixo de zero** (h=1 e h=3; validação e teste; Brasil, MATOPIBA e
  demais). A hipótese foi refutada **para este desenho** — e isso é um resultado, não um fracasso.

## Slide 3 — DescrEVE: a fábrica de eventos (explicação leiga + metodologia)

**Explicação para leigos (use esta analogia no palanque):** o satélite não fotografa chamas; ele mede
*pixels mais quentes que o entorno* — os "focos". Um incêndio de verdade aparece como vários focos, em vários
dias e por vários sensores. O **DescrEVE** ("Descrição de Eventos de Fogo", INPE) é o sistema que costura esses
focos em objetos que gente entende: **frente** = a mancha de fogo vista num dia; **evento** = o incêndio
inteiro, ao longo dos dias. A receita: desenhe um disco de 500 m em volta de cada foco do dia; una os discos
que se tocam; cada pedaço conexo é uma frente daquele dia. Se a mancha de amanhã toca a de ontem — admitindo
até **7 dias** sem detecção, por exemplo por nuvem — é o **mesmo evento**. A área do evento é a união de todas
as manchas (nunca encolhe); o crescimento do dia é só a parte ainda não coberta. Analogia: uma mancha que se
espalha num mapa, fotografada todo dia; o evento é a mancha inteira, a frente é o que a foto de hoje mostra,
e o nosso alvo é o anel novo de cada dia.

**Metodologia técnica (parâmetros do artigo, para perguntas de banca):**

1. **Entrada**: detecções de fogo ativo multissensor do Programa Queimadas/BDQueimadas — AVHRR (~1 km),
   MODIS (1 km), VIIRS banda I (375 m), 2003–presente; lotes diários UTC `[t, t+1)`; máscara de fontes
   espúrias (indústria, fotovoltaica, mineração, glint) com buffer de 1 km; enriquecimento com FRP,
   precipitação, dias consecutivos sem chuva e índice de risco; junções territoriais IBGE/ICMBio/FUNAI/INCRA.
2. **Frentes diárias**: buffer geodésico de **ρ = 500 m** (endcap quadrado) sobre cada detecção, em
   EPSG:4326 no tipo `geography`; `ST_Union` dos buffers do dia; `ST_Dump` → componentes conexos = frentes;
   agregados por frente (ΣFRP, risco médio, precipitação média, máx. de dias sem chuva).
3. **Refinamento**: `ST_Difference` da frente do dia contra a união dos footprints anteriores → só a área
   nova entra no incremento do dia (sem dupla contagem entre dias).
4. **Eventos**: uma frente continua um evento existente se intersecta o footprint dele **e** cai dentro da
   janela de continuidade **κ = 7 dias** após a última atividade (`t ≤ dmax + κ`); caso contrário, abre evento
   novo. Footprint cumulativa monotônica; fusões absorvem o evento menor (status 5).
5. **Status operacional**: 1 novo isolado (`dmin = dmax = t`); 2 ativo (recência τ ≤ 1); 3 em observação
   (2 ≤ τ ≤ 7); 4 extinto (τ > 7); 5 extinto por fusão.
6. **Saída**: tabelas `fire_front`/`fire_event` em SQL/PostGIS com duração, área incremental, FRP, nº de
   frentes, dias sem chuva, risco; tipologia de fogo em 3 classes; coerência temporal checada contra GFEDv5
   (jan–set/2025) e perímetros independentes; estudo de caso do megaincêndio do Pantanal 2020.
7. **Regime concentrado**: menos de 10% dos eventos tipo incêndio concentram >40% da área proxy e ~60% do
   FRP máximo — é a cauda pesada que nossos p99 (≈2.300 ha/dia) mostram, e a razão da métrica por evento.
8. **O que nosso release herda e o que acrescenta**: herda `event_id`, frentes e footprint do DescrEVE;
   acrescenta área em EPSG:6933 com tolerância de monotonicidade, alvo condicional à redetecção exata,
   partições temporais com purga por evento e hashes de reprodução.

**Citação obrigatória (está nos dois artigos):** Bernini, H.; Morelli, F.; Carvalho, F. G. M. de; Benedito,
G. dos S.; Silva, W. M. dos S. S.; Melo, S. L. V. de. *Modeling Multi-Sensor Daily Fire Events in Brazil: The
DescrEVE Relational Framework for Wildfire Monitoring*. **Remote Sensing 18(4), 606 (2026)**.
DOI [10.3390/rs18040606](https://doi.org/10.3390/rs18040606). PDF local: `remotesensing-18-00606-v2.pdf`.

## Slide 4 — Dados: o que é o catálogo, linha por linha

Fonte: eventos/frentes operacionais do INPE (BDQueimadas; detecção ATSR/MODIS, FRP — para contexto da
literatura: Wooster et al. 2005; Giglio et al. 2016; Setzer et al. 2019 descreve o cálculo de risco do
programa; Melo & Justino 2012 compara índices de risco Haines/Setzer). Nosso **release**
`brazil-fire-events-2025-2026 v1.0.0` (commit `3051000e`) reconstrói eventos com geometrias e dicionário de
dados próprio. Números-âncora:

- **708.657 eventos** selecionados, **1.140.439 frentes**, janela 2025-01-01 a 2026-11-09.
- `event_daily`: 1.030.521 linhas evento–dia; área da **união cumulativa** em EPSG:6933 (hectares), tolerância
  de monotonicidade 10⁻⁶ ha; geometrias com 8 casas decimais serializadas; hash WKB acumulativo por linha.
- Alvo: `[A(t+h) − A(t)]/h`, **condicionado** a existir frente exatamente em `t+h`
  (`conditional_exact_future_front`). Sem frente futura ⇒ sem rótulo (não é zero!). Coorte **C2**: ≥1
  observação antes de `t` (C3 = ≥2; C4 = gap de exatamente 1 dia, usadas em sensibilidade).
- Partições (purge_scope=group, purga por evento nas fronteiras): treino `t ≤ 2025-09-30`; validação
  out–dez/2025; teste 2026-01-01…11-09. Chaves de teste **bloqueadas** em BR-07 antes de qualquer ajuste M1.
- Seleção de eventos é por interseção com o território, mas a **geometria integral** do evento é preservada
  (importante: alvo não é recorte).

## Slide 5 — Distribuição do alvo (Figura 1 do artigo)

Do teste comum h=1 (55.609 refs): p50 = 65,48 ha/dia; p90 = 471,95; p99 = 2.312,01. h=3: p50 74,67; p90
530,35; p99 2.549,30. Consequências que você deve saber de cabeça:

- **Cauda pesada**: poucos eventos dominam qualquer métrica quadrática → métrica declarada = MAE médio por
  evento (cada evento tem 1 voto; dentro dele, média das suas referências).
- h=1 e h=3 **não são os mesmos casos**: exigem frente em datas diferentes; populações distintas.
- O alvo pode ser 0 legítimo (frente futura contida na união anterior) — o zero do comparador é diferente do
  zero do alvo.

## Slide 6 — Meteorologia: janela, regra e a errata

- Itens usados: **t−3, t−2, t−1**. O item `t` nunca entra (evita usar o dia da referência).
- Produtos via **catálogo STAC do BDEx/INPE** (`prec_merge_daily-1`, `samet_daily-1`), documentação oficial
  data.inpe.br/docs/stac. STAC é dinâmico: o inventário é um retrato, não uma versão imutável — por isso
  guardamos **snapshots locais com hashes observados e divergências STAC** registradas (BR-09/BR-10).
- Formato verificado com GDAL em amostras: MERGE GRIB2 0,1° (banda PREC, kg/m² ≡ mm); SAMeT NetCDF 0,05°
  (`tmax`, °C, `_FillValue`).
- Agregação: por dia de item, média espacial **ponderada pela área de interseção célula–geometria em
  EPSG:6933**; `prec_3d_mm` = soma dos 3 dias; `tmax_3d_C` = média dos 3 dias. Frente menor que um pixel
  recebe o valor da célula. Sem interpolação temporal.
- **Regra de aceitação (declarada antes dos erros):** fração da área coberta por células válidas ≥ 90% em
  cada dia e cada produto; `status = complete` só com os dois produtos; fração e nº de células preservados;
  ausência ≠ zero.
- **A errata (slide honesto):** o primeiro extrator dividia a área válida em m² pela área total em graus² e
  saturava em 1 — interseção parcial passava por cobertura plena. Piloto e lote concordavam entre si porque
  compartilhavam a função (coerência ≠ acurácia). Corrigido o denominador (BR-18/19 → BR-22/20 → BR-23):
  mesmas 321.864 chaves e hashes geométricos; **379 referências reclassificadas completa→incompleta (todas
  Tmax; chuva intacta em todas)**; mínimos corrigidos de cobertura: 0,99999… (chuva) e 0,90204 (Tmax) entre
  completas. BR-17 preservado como comparador histórico, reprovado para análise.
- Custos conhecidos de cobertura no teste: Brasil 55.609/57.024 (h=1), 33.834/34.989 (h=3); MATOPIBA
  12.752/12.926 e 7.306/7.437. A lacuna SAMeT de 2026-11-01 contamina exatamente as janelas de 02–04/11
  (3.264 chaves), como a regra previa.
- **Suporte temporal (limitação que você deve nomear):** MERGE termina 12Z do dia rotulado (24h anteriores);
  SAMeT é dia civil. Sobreposição ≠ identidade. Registrado no congelamento (BR-29), não resolvido.

## Slide 7 — Funil (Figura 2) e reconciliação C2

- Um erro de leitura de contrato precisa ser admitido em discussão se perguntarem: um funil inicial usou a
  coluna `eligible` como C2, mas nesse parquet `eligible ≡ target_evaluable`. Corrigido com os campos
  canônicos (`history_cohort_eligible`, `target_evaluable`, `evaluable`): toda referência C2∩alvo tem chave
  meteorológica exata e os 6 preditores finitos; a perda final é **só** Tmax incompleta.
- Números do funil h=1: treino 307.801 refs → 84.883 C2 → 30.493 C2∩alvo → 30.472 comuns; validação
  262.269 → 71.936 → 20.422 → 20.386; teste 57.024 → 55.609 comuns. h=3: 301.367 → 83.060 → 17.615 →
  17.605; 257.091 → 70.982 → 10.567 → 10.547; 34.989 → 33.834.
- Chaves congeladas (BR-29): desenvolvimento, teste Brasil e teste MATOPIBA (subconjunto exato verificado),
  com manifesto e hashes — o BR-30 conferiu os alvos reconstruídos contra as predições BR-07 **antes** do
  ajuste (diferença máxima 1e-9).

## Slide 8 — Protocolo (repita a ordem, evita pegadinha)

1. Seleção/hyperparâmetros **só no treino** (CV temporal 3 blocos: treinos até 30/04, 30/06, 31/07;
   validações 05–06, 07, 08–09/2025; purga por evento; escore MAE não negativo).
2. `StandardScaler` ajustado dentro de cada fold (nunca sobre validação/teste).
3. Grade α ∈ {0,1,10,100} → **α = 100 escolhido para A e B, nos dois horizontes** (limite da grade; se
   perguntarem por que não expandimos: decisão de orçamento pré-declarada no protocolo do benchmark —
   registrar como próximo passo, não reescrever agora).
4. Ajuste final nas chaves de treino; truncamento ≥ 0 na predição; **A e B idênticos em chaves**.
5. Baselines determinísticos recalculados nas mesmas chaves (zero, última taxa, média móvel).
6. Métricas: MAE/RMSE por linha **e** por evento; viés = predição − observado (por linha e por evento).
   Bootstrap pareado: 1.000 reamostragens de **eventos inteiros** (as duas previsões do mesmo evento viajam
   juntas), percentil 2,5/97,5, seed 42 (Efron 1979; leitura de verificação em Wilks 2011).

## Slides 9–11 — Resultados (números de memória)

Teste comum (ha/dia, MAE por evento):

|             | h=1                | h=3                |
|-------------|--------------------|--------------------|
| zero        | 119,07             | 115,79             |
| última taxa | 136,79             | 133,65             |
| média móvel | 140,60             | 136,57             |
| Ridge A     | **114,83**         | **105,46**         |
| Ridge B     | 116,91             | 109,40             |

Contrastes pareados (IC95%, 1.000 boots):

- zero − A: +4,24 [2,34; 6,15] (h1) · +10,33 [7,54; 13,22] (h3) — o histórico **supera** zero nas mesmas chaves.
- zero − B: +2,16 [0,24; 4,10] (h1) · +6,39 [3,63; 9,28] (h3) — B ainda supera zero, mas com **menos** ganho.
- A − B (o `G` da hipótese, com sinal de leitura "negativo favorece A"): validação −1,67 [−1,86; −1,50];
  teste −2,08 [−2,22; −1,94] (h1); −3,71 [−4,13; −3,27]; −3,93 [−4,23; −3,60] (h3).
- Por estrato (teste h1): MATOPIBA A 155,4 vs B 158,4 → G −2,98 [−3,26; −2,69]; demais A 101,7 vs B 103,4
  → −1,78 [−1,96; −1,60]. Sem exceção escondida.
- Detalhe que impressiona em banca: **última taxa é pior que zero** por evento (136,8 vs 119,1) — a taxa
  passada tende a superestimar a próxima; bom gancho para explicar por que o Ridge usa mais contexto.

## Slide 12 — Viés ≠ MAE (a pegadinha)

- Por linha (referência), viés h1 teste: A −12,58 → B −8,09. B **parece** menos tendencioso.
- Mas a métrica declarada é MAE por evento, e piorou (−2,08 [IC todo negativo]). Trocar de métrica depois de
  ver o resultado é p-hacking; o protocolo exige reportar ambos — fizemos.
- Por evento, o viés de A é **+21,3** (sinal trocado pela ponderação!) — mesma família de armadilha que o
  artigo observacional anterior explorou. Pesar eventos iguais ≠ pesar linhas iguais.
- Correlações univariadas (h1 teste): alvo×chuva −0,040; alvo×Tmax +0,111; por mês, Tmax +0,15/+0,18 (jan/fev)
  e +0,11/+0,13 (ago/set), ~0 abr–jul. Chuva: |r|<0,10 sempre, sinal trocando. Predição A vs observado:
  r = 0,69. Leitura: o resumo de 3 dias sobre a **área histórica** não mede umidade de combustível na borda
  ativa; a física não estava na variável que entramos.

## Slide 13 — Limitações, FAIR, futuros passos

- **Não medimos**: disponibilidade operacional (sem timestamps de publicação), outras janelas (≤1 dia da
  borda), outros produtos (vento/umidade com fontes verificadas), perda assimétrica, α>100.
- 2026 foi **examinado** (BR-07) → não é confirmação prospectiva. Prospectivo = período novo com registro de
  disponibilidade (plano §6).
- Independência do bootstrap é **aproximada**: fusões sem linhagem e vizinhança espacial violam-na.
- STAC dinâmico: a rerun pública pode pegar bytes diferentes; os hashes locais travam esta execução.
- Reproduzir: revisão do GitHub citada nos artigos (`44fc548`) → `results/cap408/` com CSVs e SHA256SUMS;
  scripts br09–br18; dados HF v1.0.0. Ambiente: `uv sync --locked --extra meteorology`.
- Frase de fechamento sugerida: "medimos o custo exato de incluir a meteorologia e ele não pagou a conta —
  publicamos o resultado mesmo assim, com as chaves abertas para quem quiser tentar outra janela."

## Perguntas esperadas (com respostas curtas)

1. **"Por que não usaram vento/umidade?"** — plano M1 restringiu a chuva+Tmax com fontes verificadas; as
   demais precisam de origem/inicialização comprovadas antes (adiamento deliberado, documentado).
2. **"α=100 é o limite — subestimou Ridge?"** — vale para A e B igualmente; direção do contraste não muda
   com o alpha na mesma grade; expansível em próximo passo (declarado).
3. **"Chuva zero é seca, certo?"** — não: ausência de célula válida ≠ precipitação zero; a coluna
   `prec_3d_mm` só existe com as 3 janelas válidas (regra 90%).
4. **"Sua validação vazou o teste?"** — não: chaves de teste bloqueadas (hash) antes do ajuste; alvos de
   teste conferidos contra BR-07 sem re-ajuste; scaler/hyper só no treino.
5. **"Por que a diferença é 'pequena' (≈2%) e ainda assim relevante?"** — porque é sistemática: mesma direção
   em 4 blocos independentes (2 épocas × 2 horizontes) e por estrato, com ICs estreitos (bootstrap por
   evento); tamanho pequeno é informação, não ruído.
6. **"O que faria a meteorologia vencer?"** — variáveis ligadas à borda ativa (umidade do combustível, vento,
   dias desde a última chuva na célula **da frente**, não da área histórica), janelas menores e disponibilidade
   operacional; nada disso foi testado aqui.

## Referências (as mesmas do artigo, em ordem)

Abatzoglou & Williams 2016 (PNAS 113:11770–11775); **Bernini et al. 2026 (Remote Sensing 18:606, DOI 10.3390/rs18040606 — DescrEVE, fonte dos eventos)**; Costa & Lagden 2026 (Firegrowth, protocolo benchmark-v0.2.3,
BR-07/BR-08 + M1 BR-23..BR-30); Costa & Lagden 2026a (dataset Brasil v1.0.0, HF); Efron 1979 (Ann Stat 7:1–26);
Giglio et al. 2016 (ESSD 8:793–811); Hoerl & Kennard 1970 (Technometrics 12:55–67); INPE BDQueimadas (2026);
INPE BRDC STAC (2026b); Jain et al. 2020 (Env Reviews 28:411–440); Melo & Justino 2012 (Mercator 11);
Setzer, Sismanoglu & Santos 2019 (INPE, risco de fogo v11); Wilks 2011 (Statistical Methods in the Atmospheric
Sciences, 3ª ed.). Links exatos nos ODTs (seção Referências).
