# Estudo de apoio — Pedro Lagden (apresentação de 12 slides, ≈12 min + 8 min de discussão)

> **Para estudar antes de apresentar.** Detalha o desenho de transferência territorial, a reconciliação que o
> permite, os números por época/estimador/mês e as limitações que a banca vai testar. Referência cruzada: o
> artigo/companheiro de Abner usa o mesmo protocolo e a mesma infraestrutura (Firegrowth benchmark-v0.2.3).

## Slides 1–2 — Pergunta, hipótese, o que este desenho NÃO é

**Pergunta:** uma CART treinada em **todo o Brasil** prevê melhor a expansão observada dos eventos de fogo que
tocam o **MATOPIBA** do que uma CART treinada **somente** no MATOPIBA?

- O que muda é **só a origem do treino**. Mesma grade de hiperparâmetros, mesmos preditores, mesma métrica de
  CV, mesmo orçamento, **mesmas chaves de avaliação** (bloqueadas antes).
- **Hipótese pré-declarada:** `D = MAE_evento(nacional) − MAE_evento(regional)`; `D < 0` com IC95% excluindo
  zero ⇒ transferência compensa.
- O que NÃO é: (i) validação em região inédita (o treino nacional contém o MATOPIBA de 2025 — é transferência
  de **abrangência**, não de domínio desconhecido [Pan & Yang 2010]); (ii) separação volume × composição
  (ambos mudam juntos — limitação declarada); (iii) confirmação prospectiva (2026 já examinado em BR-07).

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

## Slide 4 — A região (mapa do artigo, Figura 1)

- MATOPIBA = fronteira agrícola do "nordeste oriental": partes de **Maranhão, Tocantins, Piauí e Bahia**;
  definida operacionalmente por **337 municípios** (arquivo `references/municipios_matopiba.json` do release,
  base IBGE via descreve/BDQueimadas), conforme delimitação do MDA (2015). Bioma Cerrado com transição;
  fogo majoritariamente de uso (preparo de pasto/agricultura) e queimadas [Pivello 2011].
- **Critério de seleção vs geometria:** entra o evento que **toca** a região; sua geometria entra **inteira**.
  No mapa: centroides fora da área laranja são esperados — se alguém apontar, a resposta é essa, e ela importa
  porque o alvo é a área integral (não o recorte).
- População final: **123.189 eventos** regionais; teste h=1: **12.926 referências / 4.436 eventos**; h=3:
  **7.437 / 2.409** (novembro de 2026 parcial até o dia 9).

## Slide 5 — Reconciliação (BR-05): por que o pareamento é possível

Verificações executadas (todas passaram, por junção — não por contagem agregada):

1. **Todos** os 123.189 IDs regionais existem no catálogo nacional.
2. As **243.743** frentes regionais coincidem com nacionais em (front_id, dia, geometria).
3. As **207.994** combinações evento–dia regionais têm **área acumulativa idêntica** à nacional.
4. Consequência: concatenar releases **duplicaria** trajetórias; avaliar as duas árvores sobre o mesmo
   catálogo evita comparar populações disfarçadas.
5. Chaves de teste regionais **bloqueadas** (BR-05 → reconfirmadas em BR-07 contra o treino nacional e as
   predições; os artigos citam as hashes).

Detalhe honesto (limitação da própria reconciliação): as geometrias têm serialização com 8 casas decimais; a
identicidade verificada é por hash WKB dessa representação — evidência forte de estrutura idêntica, não
afirmação metafísica.

## Slide 6 — O desequilíbrio de treino é o experimento

Coorte C2 avaliável, partição de treino (2025 ≤ 30/09):

| escopo        | h=1 refs/eventos   | h=3 refs/eventos   |
|---------------|--------------------|--------------------|
| nacional      | 30.493 / 10.952    | 17.615 / 5.831     |
| regional      | 11.744 / 3.627     | 6.993 / 2.011      |

- ≈**2,6× referências**, ≈**3,0× eventos** no escopo nacional. Essa razão é o tratamento experimental;
  controlá-la (amostrar orçamento igual de eventos com composição territorial variada) é o **próximo
  experimento** natural, não este.
- Composição: o nacional traz Amazônia/Sudeste/Sul — regimes diferentes; a CART pode importar divisões úteis
  (caudas de área) ou privilégios de outros climas. O dado decide, não a intuição.

## Slide 7 — Modelos e protocolo

- **CART** [Breiman et al. 1984]: grade idêntica por escopo — profundidade {3,5,8} × amostras mínimas por
  folha {25,50,100}; CV temporal progressivo (3 blocos, purga por grupo de evento); escore MAE não negativo;
  semente 42; truncamento ≥0 na saída. Preditores (6 históricos): log(1+área acumulada), última taxa, média
  móvel de 3 taxas, gap_days, contagem de observações, consecutividade. Nada de meteorologia neste estudo.
- **Alvo condicional**: igual ao nacional — incremento médio entre t e t+h **dado frente exatamente em t+h**,
  coorte C2; ausência de redetecção = sem rótulo (zero é comparador, não preenchimento).
- **Ridge** no mesmo pareamento (α ∈ {0,1,10,100}, scaler só no treino de cada fold) como sensibilidade de
  estimador.
- **Comparadores determinísticos** (zero, última taxa, média móvel): sem parâmetros ⇒ suas predições são
  **função idêntica da história** ⇒ diferença entre escopos é 0 por construção. Isso funciona como
  **controle de integridade**: qualquer diferença ≠ 0 denunciará erro de pareamento/população.

## Slides 8–10 — Resultados (números para decorar)

Teste MATOPIBA bloqueado (ha/dia, MAE médio por evento):

| modelo             | h=1 reg → nat        | h=3 reg → nat        |
|--------------------|----------------------|----------------------|
| zero               | 169,4 (idêntico)     | 180,2 (idêntico)     |
| Ridge              | 160,8 → 154,3        | 157,7 → 150,1        |
| CART               | 164,7 → **150,7**    | 166,5 → **150,6**    |

Contraste pareado `D = nacional − regional` (IC95%, bootstrap pareado por evento, 1.000, seed 42):

| época       | h | CART                          | Ridge                        |
|-------------|---|-------------------------------|------------------------------|
| validação   | 1 | **−15,24** [−17,20; −13,28]   | −5,72 [−6,18; −5,23]         |
| validação   | 3 | **−17,58** [−20,80; −14,19]   | −6,50 [−7,34; −5,74]         |
| teste       | 1 | **−14,03** [−15,88; −12,39]   | −6,51 [−6,86; −6,14]         |
| teste       | 3 | **−15,93** [−19,08; −12,95]   | −7,68 [−8,33; −6,97]         |

Leituras: ganho relativo da CART nacional ≈ 8,5% (h1) e 9,6% (h3); direção e ordem de grandeza se repetem
**em duas épocas e dois estimadores**; controle determinístico = 0 exato (como esperado).
Desagregação mensal (h=1): o nacional vence **os 11 meses** (jan–nov/2026 parcial) com gap 10,7–20,5 ha/dia —
deslocamento de nível, não troca de ranking sazonal.

## Slide 11 — O preço: viés (a parte que a banca vai explorar)

- Viés **por referência** (previsão − alvo), teste: CART regional −10,8 (h1) / −19,6 (h3); nacional **−29,1 /
  −37,8** — a nacional **subestima mais que o dobro**. Na validação o contraste é ainda mais gritante:
  regional +5,1 vs nacional −18,1 (h1).
- Mecanismo visível no scatter (Figura 5 do artigo): folhas populadas pelo Brasil inteiro puxam a predição
  para a média global → compressão no topo da distribuição (erro menor na cauda ⇒ MAE menor; viés negativo
  maior nos grandes eventos).
- **Decisão de aplicação**: se o custo for simétrico por evento, nacional domina. Para alerta (subestimar é
  pior), a escolha correta é **função de perda assimétrica declarada antes** (ou recalibração isotônica
  regional em validação; ou ponderação de domínio) — **não** trocar a métrica depois de ver o ranking.
- RMSE por evento no teste h=1: nacional 175,0 vs regional 189,2 — também melhor. Ou seja, o ganho não é
  uma troca de métrica; a troca que existe é MAE/RMSE melhores contra viés pior, e é essa que importa.

## Slide 12 — Limitações e o que ainda não medimos

- Volume ≠ composição: não separados (declaração explícita no artigo §5).
- MATOPIBA presente no treino nacional 2025 ⇒ não é região inédita; exposição prévia.
- Detecção: nuvens/revisita correlacionam rótulo e dificuldade (alvo condicionado aceita, não modela).
- Independência entre eventos aproximada (vizinhança espacial/fusões) → ICs otimistas em princípio.
- **Contraste meteorológico de transferência ainda NÃO medido**: projeto completo = 4 modelos
  (nacional/regional × ±MERGE/SAMeT) nas **mesmas chaves regionais** com meteo válida, reportando
  `D_B − D_A`. O resultado nacional do Abner (meteo piora Ridge ~2 ha/dia) sugere **cautela**, mas não
  responde aqui.
- Geometrias: hash WKB com 8 casas — evidência estrutural, não idêntica metafísica (artigo §5).

## Slide 13 — FAIR / como reproduzir / frase final

- Dados: releases **v1.0.0** (MATOPIBA commit `9b5a8f1d`, Brasil `3051000e`) — imutáveis, com manifestos e
  dicionário de dados. Links citados no artigo.
- Código: branch `cap408-estudos-2026`, **revisão `44fc548`** no GitHub (firegrowth) — contém scripts
  br05/br07/br08, tabelas `independent_*.csv` + SHA256SUMS, configs v0.2.3 e `uv.lock`.
- Cadeia: `br05` reconcilia e trava chaves → `br07` avalia (predições bloqueadas test) → `br08` reproduz e
  contrasta; validação do contraste em `contrast-v3/validation_common_metrics.csv`.
- Frase de fechamento sugerida: "treinar no Brasil inteiro melhorou a previsão regional **no erro que
  declaramos medir**, em toda época e todo mês; piorou a tendência que alertas penalizam — a escolha entre as
  duas árvores é uma escolha de custo, e ela tem que ser feita antes de olhar qualquer número."

## Perguntas esperadas (respostas curtas)

1. **"Ganho não pode vir só de mais dados?"** — Pode. Volume e composição mudam juntos; reamostragem com
   orçamento igual separaria. Declarado como limitação e como próximo passo.
2. **"Por que não reportar RMSE como métrica primária?"** — O alvo tem cauda pesada; um evento gigante
   governaria o RMSE. A métrica declarada (MAE por evento) foi escolhida no protocolo antes do contraste,
   e o RMSE não inverte nada: por evento no teste, nacional 175,0 vs regional 189,2 (h=1).
3. **"Se vocês dois usam o mesmo pipeline, o que Pedro testa de fato?"** — Origem do treino com avaliação
   fixa; Abner testa atributos com população fixa. Os dois são pareados e independentes.
4. **"Chuva/Tmax entrariam aqui?"** — Não neste artigo; o contraste de transferência meteorológica é o
   desenho de 4 modelos descrito no slide 11, ainda pendente.
5. **"A purga por grupo evitou vazamento de eventos entre épocas?"** — Sim: mesmo evento nunca aparece em
   treino e validação/teste (group purge nas fronteiras), e os folds internos excluem grupos da janela de
   validação.
6. **"Por que a nacional subestima mais?"** — Contração das folhas para a média global do alvo (shrinkage
   implícito em mínimos por folha 25–100 e profundidades ≤8), visível no scatter log-log.

## Tabelas de apoio para a discussão (números verificados)

Teste (matopiba_common_test) — MAE médio por evento, h=1 (h=3):

| modelo             | treino regional      | treino nacional      |
|--------------------|----------------------|----------------------|
| zero               | 169,4 (180,2)        | idem (determinístico)|
| Ridge              | 160,8 (157,7)        | 154,3 (150,1)        |
| CART               | 164,7 (166,5)        | 150,7 (150,6)        |

RMSE por evento, h=1 (h=3): CART 189,2 (187,5) regional → 175,0 (171,5) nacional; Ridge 184,1 (177,3) →
178,3 (170,5). Ou seja, a vantagem nacional não é um artefato da métrica MAE.

Validação 2025 (out–dez, mesmas chaves em ambos os escopos) — MAE por evento, h=1 (h=3): zero 144,8 (150,5);
Ridge regional 136,1 (133,1) vs nacional 130,4 (126,6); CART regional 142,9 (145,7) vs nacional 127,6 (128,1).
Viés por referência, validação h=1: regional **+5,1** vs nacional **−18,1** — na validação a regional quase não
é tendenciosa e ainda assim perde o MAE: bom exemplo do trade-off ao vivo.
