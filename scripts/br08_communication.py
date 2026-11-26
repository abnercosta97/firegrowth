"""Create the BR-08 report, five figures, and a new ODP slide deck.

Inputs are the independently reproduced BR-07 tables. Existing academic
materials are never opened for writing or overwritten.
"""

# Report prose and slide copy intentionally contain long, human-readable lines.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from odf.draw import Frame, Image, Page, TextBox
from odf.opendocument import OpenDocumentPresentation
from odf.style import MasterPage, PageLayout, Style
from odf.text import P

NAVY = "163A5F"
TEAL = "138A8A"
ORANGE = "E58B2A"
GRAY = "5B6573"
PALE = "EEF3F7"


def plot_color(value: str) -> str:
    return f"#{value}"


OUT_NAMES = [
    "fig01_benchmark_flow.png",
    "fig02_brazil_performance.png",
    "fig03_matopiba_train_contrast.png",
    "fig04_paired_transfer.png",
    "fig05_territorial_strata.png",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs(reproduction: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    manifest_path = reproduction / "reproduction_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest["output_hashes"].items():
        if sha256(reproduction / name) != expected:
            raise ValueError(f"reproduction table hash mismatch: {name}")
    return (
        pd.read_csv(reproduction / "independent_metrics.csv"),
        pd.read_csv(reproduction / "independent_paired_comparisons.csv"),
        manifest,
    )


def fig_flow(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axis("off")
    boxes = [
        (0.02, "DescrEVE\nfrentes v1.0.0"),
        (0.22, "União cumulativa\npor evento e dia"),
        (0.42, "Histórico em t\nC2 + partições"),
        (0.62, "Alvo condicional\nfrente exata em t+h"),
        (0.82, "Teste 2026\nmodelos congelados"),
    ]
    for x, label in boxes:
        ax.text(
            x + 0.075,
            0.53,
            label,
            ha="center",
            va="center",
            fontsize=10,
            color=plot_color(NAVY),
            bbox={
                "boxstyle": "round,pad=0.7",
                "facecolor": plot_color(PALE),
                "edgecolor": plot_color(TEAL),
                "linewidth": 1.5,
            },
            transform=ax.transAxes,
        )
    for x in [0.175, 0.375, 0.575, 0.775]:
        ax.annotate(
            "",
            xy=(x + 0.04, 0.53),
            xytext=(x, 0.53),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": plot_color(ORANGE), "lw": 2},
        )
    ax.text(
        0.5,
        0.08,
        "Estimando: [A(t+h) − A(t)] / h, em ha/dia; sem frente futura não é crescimento zero.",
        ha="center",
        fontsize=9,
        color=plot_color(GRAY),
        transform=ax.transAxes,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_brazil(metrics: pd.DataFrame, path: Path) -> None:
    sub = metrics.query(
        "evaluation_population == 'brazil_test' and territory_stratum == 'all_Brazil_selected_events'"
    )
    models = ["zero", "last_value", "moving_average", "ridge", "decision_tree"]
    labels = ["Zero", "Última taxa", "Média móvel", "Ridge", "Árvore"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, horizon in zip(axes, (1, 3), strict=True):
        data = sub.query("horizon_days == @horizon").set_index("model").loc[models]
        bars = ax.bar(
            labels,
            data.mae_event_weighted,
            color=[plot_color(c) for c in [GRAY, GRAY, GRAY, TEAL, ORANGE]],
        )
        ax.set_title(f"Horizonte {horizon} dia{'s' if horizon > 1 else ''}")
        ax.set_ylabel("MAE com peso igual por evento (ha/dia)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.22)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    fig.suptitle(
        "Teste nacional: erro por modelo", color=plot_color(NAVY), fontsize=15, weight="bold"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_matopiba(metrics: pd.DataFrame, path: Path) -> None:
    sub = metrics.query("evaluation_population == 'matopiba_common_test'")
    models = ["zero", "last_value", "moving_average", "ridge", "decision_tree"]
    labels = ["Zero", "Última", "Média móvel", "Ridge", "Árvore"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = np.arange(len(models))
    width = 0.36
    for ax, horizon in zip(axes, (1, 3), strict=True):
        b = sub.query("horizon_days == @horizon and training_scope == 'brazil_train'")
        m = sub.query("horizon_days == @horizon and training_scope == 'matopiba_train'")
        b = b.set_index("model").loc[models]
        m = m.set_index("model").loc[models]
        ax.bar(
            x - width / 2,
            b.mae_event_weighted,
            width,
            label="Treino Brasil",
            color=plot_color(TEAL),
        )
        ax.bar(
            x + width / 2,
            m.mae_event_weighted,
            width,
            label="Treino MATOPIBA",
            color=plot_color(ORANGE),
        )
        ax.set_xticks(x, labels, rotation=25)
        ax.set_title(f"Horizonte {horizon} dia{'s' if horizon > 1 else ''}")
        ax.set_ylabel("MAE por evento (ha/dia)")
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "MATOPIBA: os dois treinos nas mesmas chaves",
        color=plot_color(NAVY),
        fontsize=15,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_transfer(paired: pd.DataFrame, path: Path) -> None:
    sub = paired.query(
        "evaluation_population == 'matopiba_common_test' and training_scope == 'brazil_train_minus_matopiba_train'"
    ).copy()
    models = ["ridge", "decision_tree"]
    labels = ["Ridge", "Árvore"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True)
    for ax, horizon in zip(axes, (1, 3), strict=True):
        data = sub.query("horizon_days == @horizon").set_index("model").loc[models]
        y = np.arange(len(models))
        x = data.event_weighted_mae_difference.to_numpy()
        low = data.ci_low.to_numpy()
        high = data.ci_high.to_numpy()
        ax.errorbar(
            x,
            y,
            xerr=[x - low, high - x],
            fmt="o",
            color=plot_color(TEAL),
            capsize=4,
            lw=2,
        )
        ax.axvline(0, color=plot_color(GRAY), lw=1, linestyle="--")
        ax.set_yticks(y, labels)
        ax.set_title(f"h={horizon}")
        ax.grid(axis="x", alpha=0.22)
    axes[0].set_xlabel("MAE Brasil − MATOPIBA (ha/dia); negativo favorece Brasil")
    axes[1].set_xlabel("Diferença pareada (ha/dia)")
    fig.suptitle(
        "Comparação pareada no teste comum MATOPIBA (IC 95%)",
        color=plot_color(NAVY),
        fontsize=14,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_strata(metrics: pd.DataFrame, path: Path) -> None:
    sub = metrics.query(
        "evaluation_population == 'brazil_test' and model in ['ridge', 'decision_tree']"
    )
    strata = [
        "all_Brazil_selected_events",
        "MATOPIBA_selected_event",
        "other_Brazil_selected_event",
    ]
    labels = ["Brasil completo", "MATOPIBA", "Demais Brasil"]
    x = np.arange(len(strata))
    width = 0.18
    colors = {
        ("ridge", 1): plot_color(TEAL),
        ("decision_tree", 1): "#71B7B7",
        ("ridge", 3): plot_color(ORANGE),
        ("decision_tree", 3): "#F2C078",
    }
    fig, ax = plt.subplots(figsize=(10, 4.6))
    positions = [x - 1.5 * width, x - 0.5 * width, x + 0.5 * width, x + 1.5 * width]
    specs = [("ridge", 1), ("decision_tree", 1), ("ridge", 3), ("decision_tree", 3)]
    for pos, (model, horizon) in zip(positions, specs, strict=True):
        vals = []
        for stratum in strata:
            row = sub.loc[
                sub["territory_stratum"].eq(stratum)
                & sub["model"].eq(model)
                & sub["horizon_days"].eq(horizon)
            ]
            vals.append(float(row.mae_event_weighted.iloc[0]))
        name = f"{'Ridge' if model == 'ridge' else 'Árvore'}, h={horizon}"
        ax.bar(pos, vals, width, label=name, color=colors[(model, horizon)])
    ax.set_xticks(x, labels)
    ax.set_ylabel("MAE por evento (ha/dia)")
    ax.set_title("Estratos territoriais do teste Brasil", color=plot_color(NAVY), weight="bold")
    ax.legend(ncols=2, frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def set_cell_shading(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_page_field(paragraph: Any) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for element in (begin, instruction, separate, text, end):
        run._r.append(element)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for i, text in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = text
        set_cell_shading(cell, NAVY)
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.font.bold = True
            run.font.size = Pt(8)
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = text
            for paragraph in cells[i].paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.size = Pt(8)


def add_figure(doc: Document, path: Path, caption: str, width: float = 6.1) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(4)
    for run in cap.runs:
        run.italic = True
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string(GRAY)


def add_report(
    metrics: pd.DataFrame, paired: pd.DataFrame, figs: dict[str, Path], out: Path
) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(1.7)
    sec.bottom_margin = Cm(1.6)
    sec.left_margin = sec.right_margin = Cm(1.9)
    normal = doc.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(9.5)
    normal.paragraph_format.space_after = Pt(4)
    for name in ("Title", "Heading 1", "Heading 2"):
        doc.styles[name].font.color.rgb = RGBColor.from_string(NAVY)
    header = sec.header.paragraphs[0]
    header.text = "CAP-408-3  |  Firegrowth  |  Brasil • 2025–2026"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for r in header.runs:
        r.font.size = Pt(8)
        r.font.color.rgb = RGBColor.from_string(GRAY)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("BR-08 • relatório reproduzível • ")
    add_page_field(footer)

    def page(title: str, subtitle: str | None = None) -> None:
        if len(doc.paragraphs) > 0:
            doc.add_page_break()
        doc.add_heading(title, level=1)
        if subtitle:
            p = doc.add_paragraph(subtitle)
            p.runs[0].italic = True

    # 1 — Cover and abstract
    doc.add_paragraph("CAP-408-3 • COMPUTAÇÃO APLICADA ÀS CIÊNCIAS ATMOSFÉRICAS")
    doc.add_heading("Crescimento observado de eventos de fogo", 0)
    p = doc.add_paragraph(
        "Benchmark retrospectivo nacional e contraste de generalização no MATOPIBA"
    )
    p.runs[0].bold = True
    p.runs[0].font.size = Pt(15)
    doc.add_paragraph(
        "Relatório técnico-científico • versão de trabalho BR-08 • 25 de novembro de 2026"
    )
    doc.add_paragraph(
        "Pergunta. Em referências com histórico e redetecção exata no horizonte, como se comparam "
        "baselines, Ridge e árvore de decisão na previsão da taxa média de expansão da extensão "
        "espacial observada? No teste comum MATOPIBA, o treinamento nacional generaliza melhor "
        "que o treinamento regional?"
    )
    doc.add_heading("Resumo", level=2)
    doc.add_paragraph(
        "Usamos frentes do release Brasil v1.0.0 e um protocolo temporal congelado em 2025. O "
        "desfecho é condicional à presença de frente exatamente em t+h; não representa área "
        "queimada, continuidade física do fogo nem previsão operacional em tempo real. No teste "
        "retrospectivo até 9 de novembro de 2026, a árvore teve menor MAE com peso igual por evento "
        "no Brasil completo em h=1 (113,88 ha/dia), enquanto Ridge foi melhor em h=3 (104,68). "
        "Nas chaves comuns MATOPIBA, treinar no Brasil reduziu o MAE por evento em relação ao "
        "treino regional: diferença pareada Brasil−regional de −6,51/−14,03 ha/dia em h=1 e "
        "−7,68/−15,93 em h=3 para Ridge/árvore. Tamanho amostral e composição territorial mudam "
        "juntos, portanto o contraste não identifica efeito causal de mais dados."
    )
    add_table(
        doc,
        ["Produto", "Valor"],
        [
            ["Release", "v1.0.0 • commit 3051000e…"],
            ["Protocolo", "benchmark-v0.2.3 • C2"],
            ["Teste Brasil", "57.024 refs / 18.119 eventos (h1); 34.989 / 9.933 (h3)"],
            ["Teste comum MATOPIBA", "12.926 / 4.436 (h1); 7.437 / 2.409 (h3)"],
            ["Execução", "BR-07-20261124 • hashes em manifestos"],
        ],
    )

    # 2 — Question and estimand
    page("1. Pergunta científica e interpretação")
    doc.add_paragraph(
        "Eventos DescrEVE são objetos observacionais construídos a partir de detecções e frentes. "
        "O estudo avalia se informação histórica sobre a geometria já observada ajuda a antecipar "
        "o incremento da extensão registrada nos próximos um ou três dias. A pergunta é preditiva "
        "e condicionada à oportunidade retrospectiva de observar uma frente futura no mesmo ID."
    )
    doc.add_paragraph(
        "Para evento e, referência t e horizonte h, Aₑ(t) é a área da união cumulativa de frentes "
        "até t, calculada em EPSG:6933. O alvo é gₑ(t,h)=[Aₑ(t+h)−Aₑ(t)]/h, em hectares por dia. "
        "Uma frente em t+h é requisito para definir a população; não se substitui ausência por zero. "
        "Assim, o estimando descreve expansão média da extensão espacial observada entre duas "
        "frentes, não o crescimento diário contínuo nem velocidade de propagação."
    )
    doc.add_paragraph(
        "A referência é retrospectiva ao fechamento do dia UTC. Como não existe histórico validado "
        "de disponibilidade dos produtos no instante t, os resultados não são apresentados como "
        "previsões que poderiam ter sido emitidas operacionalmente naquele dia."
    )
    doc.add_heading("Hipóteses de trabalho", level=2)
    doc.add_paragraph(
        "(i) Modelos supervisionados podem superar o baseline zero nas populações condicionais; (ii) treino Brasil pode generalizar para MATOPIBA; (iii) eventual vantagem não será atribuída somente ao volume, pois composição e tamanho mudam simultaneamente."
    )

    # 3 — Data and provenance
    page("2. Dados e proveniência")
    doc.add_paragraph(
        "A entrada principal é brazil-fire-events-2025-2026, release v1.0.0, commit "
        "3051000e99a064fdbe68495c64e818fb9e916f98. O manifesto local foi verificado pelos "
        "benchmarks; o período observacional vai de 2025-01-01 a 2026-11-09. O release declara "
        "708.657 eventos, 1.140.439 frentes e 6.589.908 detecções. Para o contraste regional, "
        "MATOPIBA v1.0.0 (commit 9b5a8f1dae609b1f00fee55b99bf27be969bf737) foi reconciliado: "
        "123.189/123.189 IDs regionais estão no release Brasil e 243.743 frentes coincidem em ID, "
        "data e geometria."
    )
    doc.add_paragraph(
        "A área é a extensão integral de cada evento selecionado por ao menos uma frente que "
        "intersecta a região. Não recortamos todas as frentes no limite estadual/regional: as "
        "métricas territoriais não são hectares exclusivamente dentro da fronteira. O universo "
        "MATOPIBA é identificado pelo pertencimento ao release regional versionado, não por uma "
        "reclassificação pós-hoc das métricas."
    )
    doc.add_paragraph(
        "Fonte nacional: Hugging Face, abnercosta97/brazil-fire-events-2025-2026, tag v1.0.0. "
        "Fonte regional: abnercosta97/matopiba-fire-events, tag v1.0.0. Os resultados e as tabelas "
        "grandes permanecem em armazenamento local de derivados, com checksums e manifestos. "
        "Antes de qualquer divulgação pública, confirmar termos de redistribuição de dados e "
        "derivados conforme a nota de licenciamento."
    )
    doc.add_heading("Limites dos dados", level=2)
    doc.add_paragraph(
        "Cobertura de detecção não é cobertura física completa; fusões históricas não têm linhagem autoritativa; e 2026 termina em 9 de novembro. Ausência de frente não prova ausência de fogo."
    )

    # 4 — processing
    page("3. Processamento e controle de qualidade")
    doc.add_paragraph(
        "As geometrias das frentes são organizadas por evento e data UTC. Em cada data calcula-se "
        "a união diária; em seguida, a união cumulativa do evento até a referência. A área é medida "
        "em projeção equivalente. A monotonicidade cumulativa é verificada com tolerância de "
        "1e-6 ha. As referências futuras são ligadas por event_id e data exata, sem interpolar dias "
        "ausentes. A taxa média é o incremento dividido por h."
    )
    doc.add_paragraph(
        "A reconciliação BR-05 verificou, além dos 123.189 eventos comuns, 243.743 frentes com "
        "geometrias idênticas e 207.994 chaves evento–dia sem diferença nos conjuntos contribuintes "
        "ou áreas derivadas. Isso reduz o risco de atribuir ao modelo diferenças causadas por uma "
        "extração regional divergente. Os benchmarks de entrada e arquivos de saída BR-07 tiveram "
        "seus hashes conferidos antes da avaliação e da reprodução independente."
    )
    add_figure(
        doc,
        figs["flow"],
        "Figura 1 — Fluxo de construção do alvo condicional e avaliação temporal.",
        width=6.2,
    )
    doc.add_paragraph(
        "A Figura 1 destaca a distinção central do desenho: a condição de observação futura define "
        "quem pode ser avaliado; atributos de predição são calculados somente a partir da informação "
        "histórica disponível em t."
    )

    # 5 — design
    page("4. Desenho temporal, coorte e modelos")
    doc.add_paragraph(
        "C2 exige ao menos uma observação anterior à referência. Desenvolvimento ocorre em 2025, "
        "com treino até 30 de setembro e validação até 31 de dezembro. A purga é por grupo/evento "
        "para evitar que referências do mesmo evento cruzem partições ou que o alvo atravesse o "
        "limite temporal. O teste é o período de 2026 disponível no release, até 9 de novembro."
    )
    add_table(
        doc,
        ["Família", "Definição"],
        [
            ["Baselines", "Zero; última taxa observada; média móvel de taxas"],
            ["Ridge", "StandardScaler + Ridge; alpha selecionado em folds temporais forward"],
            ["Árvore", "CART; profundidade e tamanho mínimo de folha selecionados no treino"],
            [
                "Atributos",
                "log1p área conhecida, última taxa, média móvel, gap, contagem prévia, consecutividade",
            ],
        ],
    )
    doc.add_paragraph(
        "A seleção de hiperparâmetros usa apenas folds forward dentro do período de treino de 2025; "
        "o modelo escolhido é reajustado em todo o treino. Predições negativas são truncadas em zero, "
        "coerentemente com o alvo geométrico não negativo. Modelos Ridge e árvore são carregados "
        "dos artefatos persistidos; nenhum ajuste foi feito sobre 2026."
    )
    doc.add_paragraph(
        "As métricas são calculadas por referência e com peso igual por evento. Diferenças de MAE "
        "são pareadas por chave e intervalos são obtidos reamostrando eventos inteiros (seed 42, "
        "1.000 réplicas). A dependência entre eventos por fusões não rastreadas pode reduzir a "
        "cobertura real desses intervalos."
    )

    # 6 — sample
    page("5. Populações de teste")
    add_table(
        doc,
        ["População", "Horizonte", "Referências", "Eventos"],
        [
            ["Brasil completo", "1 dia", "57.024", "18.119"],
            ["Brasil completo", "3 dias", "34.989", "9.933"],
            ["MATOPIBA comum", "1 dia", "12.926", "4.436"],
            ["MATOPIBA comum", "3 dias", "7.437", "2.409"],
        ],
    )
    doc.add_paragraph(
        "A população é deliberadamente condicional: inclui somente referências com história C2 e "
        "frente exata em t+h após a purga temporal. Os denominadores não estimam todas as queimadas, "
        "todos os eventos ou todos os dias no Brasil. O subconjunto comum MATOPIBA usa as mesmas "
        "chaves para previsões do modelo treinado no Brasil e do treinado regionalmente."
    )
    doc.add_paragraph(
        "Dentro do teste nacional, os estratos são definidos pelo pertencimento de event_id ao "
        "universo de eventos do release MATOPIBA. Assim, o estrato MATOPIBA tem 12.926 referências "
        "em h=1 e 7.437 em h=3; o restante tem 44.098 e 27.552. Estrato territorial e população "
        "comum respondem perguntas distintas: a primeira mantém o treino Brasil e descreve onde "
        "estão seus erros; a segunda compara dois treinamentos na mesma amostra regional."
    )
    doc.add_paragraph(
        "A distribuição de casos avaliáveis pode favorecer eventos mais observados e de maior "
        "extensão, pois eventos sem histórico ou sem redetecção exata são excluídos. Portanto, a "
        "generalização estatística deve permanecer restrita às populações e definições acima."
    )

    # 7 — national results
    page("6. Resultados: Brasil completo")
    add_figure(
        doc, figs["brazil"], "Figura 2 — MAE por evento no teste Brasil; menor é melhor.", width=6.2
    )
    national = metrics.query(
        "evaluation_population == 'brazil_test' and territory_stratum == 'all_Brazil_selected_events'"
    )
    rows = []
    for h in (1, 3):
        for _model, name in [("zero", "Zero"), ("ridge", "Ridge"), ("decision_tree", "Árvore")]:
            r = national.query("horizon_days == @h and model == @_model").iloc[0]
            rows.append(
                [
                    f"h={h}",
                    name,
                    f"{r.mae_row:.2f}",
                    f"{r.mae_event_weighted:.2f}",
                    f"{r.rmse_event_weighted:.2f}",
                ]
            )
    add_table(doc, ["Horizonte", "Modelo", "MAE/linha", "MAE/evento", "RMSE/evento"], rows)
    doc.add_paragraph(
        "A árvore obtém o menor MAE por evento em h=1 (113,88 ha/dia), por margem pequena sobre "
        "Ridge (113,98); Ridge lidera em h=3 (104,68 contra 106,75 da árvore). Ambos reduzem o "
        "MAE por evento frente ao baseline zero, com diferenças pareadas positivas de 4,01 e 3,92 "
        "ha/dia em h=1, e 7,62 e 9,69 em h=3 (zero menos árvore/Ridge; ICs de 95% disponíveis "
        "na tabela de comparações). Os rankings variam conforme horizonte e ponderação por linha "
        "ou evento, então não há um campeão universal para toda população."
    )

    # 8 — regional
    page("7. Resultados: comparação comum MATOPIBA")
    add_figure(
        doc,
        figs["matopiba"],
        "Figura 3 — Treino Brasil versus treino MATOPIBA nas mesmas chaves de teste.",
        width=6.2,
    )
    add_figure(
        doc,
        figs["transfer"],
        "Figura 4 — Diferença pareada de MAE por evento (Brasil − regional), com IC bootstrap de 95%.",
        width=5.5,
    )
    doc.add_paragraph(
        "Em h=1, MAE por evento dos modelos treinados no Brasil é 154,29 para Ridge e 150,66 para "
        "árvore, contra 160,80 e 164,68 após treino MATOPIBA. Em h=3, os valores são 150,05 e "
        "150,57 no treino Brasil, contra 157,74 e 166,50 no treino regional. As diferenças pareadas "
        "(Brasil menos regional) favorecem treino Brasil: Ridge −6,51 [−6,86; −6,14] e árvore "
        "−14,03 [−15,88; −12,39] em h=1; Ridge −7,68 [−8,33; −6,97] e árvore −15,93 "
        "[−19,08; −12,95] em h=3."
    )
    doc.add_paragraph(
        "Como os releases e a composição dos conjuntos de treino diferem, o padrão demonstra melhor "
        "transferência observada do modelo nacional para este teste, mas não prova que o número de "
        "exemplos causou a melhora. Baselines são idênticos nas duas linhas por definição."
    )

    # 9 — strata and uncertainty
    page("8. Estratos, incerteza e limitações")
    add_figure(
        doc,
        figs["strata"],
        "Figura 5 — MAE por evento para Ridge e árvore nos estratos territoriais do teste Brasil.",
        width=6.1,
    )
    doc.add_paragraph(
        "O erro por evento é maior no estrato MATOPIBA que no restante do Brasil para os dois "
        "modelos: em h=1, Ridge 154,29 versus 100,91 e árvore 150,66 versus 101,96; em h=3, Ridge "
        "150,05 versus 90,15 e árvore 150,57 versus 92,72. A estratificação é descritiva e baseada "
        "no universo regional versionado; não confere interpretação causal à diferença."
    )
    doc.add_heading("Fontes de incerteza", level=2)
    for item in [
        "Seleção condicional à história observada e a uma frente exata futura; não representa casos sem redetecção.",
        "2026 é um período parcial e retrospectivo, com possíveis mudanças temporais e disponibilidade não operacional validada.",
        "IDs podem compartilhar trajetória por fusões; a linhagem não permite garantir independência entre unidades bootstrap.",
        "Extensão geométrica observada depende da resolução, reconstrução e regras do catálogo; não é cicatriz física.",
        "Área integral de eventos intersectantes não equivale a área contida estritamente no limite administrativo.",
        "Meteorologia foi adiada após divergências de assets e cobertura incompleta; não há estimativa de ganho meteorológico.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # 10 — FAIR conclusions
    page("9. Reprodutibilidade, FAIR e conclusão")
    doc.add_paragraph(
        "A reprodução independente leu o Parquet de previsões via DuckDB e recalculou métricas e "
        "bootstrap por evento com uma implementação NumPy/Pandas que não importa o avaliador BR-07 "
        "nem reajusta estimadores. Os 50 grupos de métricas e 110 comparações pareadas coincidiram "
        "exatamente com os CSVs originais; diferenças máximas foram zero. Os manifestos e hashes "
        "de chaves, previsões e modelos foram verificados. Scripts, tabelas de reprodução e figuras "
        "acompanham este pacote."
    )
    doc.add_paragraph(
        "FAIR: arquivos tabulares são Parquet/CSV, datas e unidades estão declaradas, configuração "
        "e seeds estão versionadas e cada saída possui SHA-256. Os dados de origem são acessados "
        "por release e commit; este pacote não redistribui os Parquets de origem. A licença do "
        "software (BSD-3-Clause) não substitui a confirmação dos termos dos dados e derivados. "
        "Acesso aos grandes resultados é local conforme caminhos do manifesto; publicação exige "
        "aprovação de licença e revisão editorial."
    )
    doc.add_heading("Conclusão", level=2)
    doc.add_paragraph(
        "Para eventos com histórico C2 e redetecção exata, modelos supervisionados melhoram o "
        "baseline zero em parte das populações e horizontes. No teste comum MATOPIBA, os estimadores "
        "treinados no Brasil têm menor MAE por evento do que os regionais. O resultado é compatível "
        "com transferência útil para o domínio regional, mas tamanho de amostra e composição não "
        "foram isolados. Próximos passos: revisão independente, avaliação da estabilidade temporal "
        "e estudos futuros com linhagem/cobertura melhores; meteorologia somente em protocolo e "
        "snapshot separados."
    )
    doc.add_heading("Referências e artefatos", level=2)
    for ref in [
        "INPE/DescrEVE. Brazil Fire Events 2025–2026, release v1.0.0, commit 3051000e99a064fdbe68495c64e818fb9e916f98.",
        "INPE/DescrEVE. MATOPIBA Fire Events 2025–2026, release v1.0.0, commit 9b5a8f1dae609b1f00fee55b99bf27be969bf737.",
        "Firegrowth. Protocolo nacional benchmark-v0.2.3; manifestos BR-04, BR-05 e BR-07 associados.",
        "Bernini et al. (2026). DescrEVE. Remote Sensing, 18(4), 606. doi:10.3390/rs18040606.",
        "CAP-408-3. Trabalho_Alunos.json: relatório 8–12 páginas, 4–6 figuras e apresentação 12 + 8 minutos.",
    ]:
        doc.add_paragraph(ref, style="List Bullet")
    doc.core_properties.title = "Crescimento observado de eventos de fogo — BR-08"
    doc.core_properties.subject = "CAP-408-3 • benchmark observacional v0.2.3 • Brasil/MATOPIBA"
    doc.core_properties.author = "Projeto Firegrowth — CAP-408-3"
    doc.save(out)


def add_textbox(page: Any, text: str, x: str, y: str, width: str, height: str, style: Any) -> None:
    frame = Frame(anchortype="paragraph", x=x, y=y, width=width, height=height, stylename=style)
    box = TextBox()
    for line in text.split("\n"):
        box.addElement(P(text=line))
    frame.addElement(box)
    page.addElement(frame)


def add_slide_image(
    doc: OpenDocumentPresentation,
    page: Any,
    image_path: Path,
    x: str,
    y: str,
    width: str,
    height: str,
) -> None:
    href = doc.addPicture(str(image_path))
    frame = Frame(anchortype="paragraph", x=x, y=y, width=width, height=height)
    frame.addElement(Image(href=href, type="simple", show="embed", actuate="onLoad"))
    page.addElement(frame)


def make_odp(figs: dict[str, Path], metrics: pd.DataFrame, paired: pd.DataFrame, out: Path) -> None:
    doc = OpenDocumentPresentation()
    layout = PageLayout(name="Wide")
    layout.addElement(
        __import__("odf.style", fromlist=["PageLayoutProperties"]).PageLayoutProperties(
            pagewidth="28cm", pageheight="15.75cm", printorientation="landscape"
        )
    )
    doc.automaticstyles.addElement(layout)
    master = MasterPage(name="Default", pagelayoutname="Wide")
    doc.masterstyles.addElement(master)

    title_style = Style(name="SlideTitle", family="graphic")
    title_style.addElement(
        __import__("odf.style", fromlist=["TextProperties"]).TextProperties(
            fontfamily="Liberation Sans", fontsize="24pt", fontweight="bold", color=f"#{NAVY}"
        )
    )
    doc.automaticstyles.addElement(title_style)
    body_style = Style(name="SlideBody", family="graphic")
    body_style.addElement(
        __import__("odf.style", fromlist=["TextProperties"]).TextProperties(
            fontfamily="Liberation Sans", fontsize="16pt", color="#263746"
        )
    )
    doc.automaticstyles.addElement(body_style)
    small_style = Style(name="SlideSmall", family="graphic")
    small_style.addElement(
        __import__("odf.style", fromlist=["TextProperties"]).TextProperties(
            fontfamily="Liberation Sans", fontsize="11pt", color=f"#{GRAY}"
        )
    )
    doc.automaticstyles.addElement(small_style)

    slides: list[tuple[str, str, str | None, str]] = [
        (
            "Crescimento observado de eventos de fogo",
            "Benchmark retrospectivo Brasil × MATOPIBA\nCAP-408-3 • 12 min + 8 min para discussão • 25 nov 2026",
            None,
            "Título e pergunta de pesquisa.",
        ),
        (
            "Pergunta e estimando",
            "Prever a taxa média de expansão da extensão espacial registrada?\n g(t,h) = [A(t+h) − A(t)] / h  •  h = 1 e 3 dias\nCondicional à frente exata em t+h; não é área queimada nem velocidade de propagação.",
            None,
            "Explicitar o que a previsão mede e a condição do estimando.",
        ),
        (
            "Dados e universo",
            "DescrEVE Brasil v1.0.0 • 2025-01-01 a 2026-11-09\n708.657 eventos • 1.140.439 frentes • 6.589.908 detecções\nMATOPIBA v1.0.0: 123.189 eventos reconciliados com o release Brasil.",
            None,
            "Apresentar fontes, período parcial e release congelado.",
        ),
        (
            "Do catálogo ao alvo",
            "1. União cumulativa por evento e dia\n2. Histórico em t; C2 requer observação anterior\n3. Alvo só quando há frente na data exata t+h\n4. Ausência de frente ≠ crescimento zero",
            "flow",
            "Usar a figura para separar história de elegibilidade futura.",
        ),
        (
            "Partições e modelos",
            "Treino até 30/09/2025 • validação até 31/12/2025\nTeste temporal 2026 • purga por evento\nBaselines: zero, última taxa, média móvel\nModelos congelados: Ridge e CART; meteorologia fora do escopo.",
            None,
            "Enfatizar que não houve ajuste com dados de teste.",
        ),
        (
            "Populações condicionais",
            "Brasil: h1 57.024 referências / 18.119 eventos\nh3 34.989 / 9.933\nMATOPIBA comum: h1 12.926 / 4.436\nh3 7.437 / 2.409",
            None,
            "Definir os denominadores antes de mostrar desempenho.",
        ),
        (
            "Brasil completo",
            "MAE com peso igual por evento (ha/dia).\nÁrvore: 113,88 em h1 • Ridge: 104,68 em h3.\nModelos supervisionados superam zero em média, mas rankings dependem de horizonte e ponderação.",
            "brazil",
            "Não selecionar campeão universal; contrastar h1 e h3.",
        ),
        (
            "Teste comum MATOPIBA",
            "Mesmas chaves para ambos os treinamentos.\nMAE por evento, h1: Ridge 154,29 vs 160,80; árvore 150,66 vs 164,68.\nh3: Ridge 150,05 vs 157,74; árvore 150,57 vs 166,50.",
            "matopiba",
            "Apresentar comparação justa por mesma população.",
        ),
        (
            "Diferenças pareadas",
            "Brasil − regional (ha/dia); valores negativos favorecem treino Brasil.\nRidge: −6,51 [−6,86; −6,14] em h1; −7,68 [−8,33; −6,97] em h3.\nÁrvore: −14,03 [−15,88; −12,39] em h1; −15,93 [−19,08; −12,95] em h3.",
            "transfer",
            "Intervalos bootstrap por evento, 1.000 réplicas, seed 42.",
        ),
        (
            "Estratos do teste Brasil",
            "Pertencimento a MATOPIBA usa o universo versionado de event_id.\nEventos são selecionados por interseção, mas mantém-se sua extensão integral.\nO estrato não significa área totalmente dentro da fronteira.",
            "strata",
            "Evitar interpretação territorial de áreas recortadas.",
        ),
        (
            "O que os resultados permitem dizer",
            "O modelo nacional teve menor erro no teste comum MATOPIBA.\nIsso indica transferência observada neste desenho.\nNão identifica efeito causal do número de exemplos: tamanho e composição variam juntos.",
            None,
            "Fazer interpretação cautelosa e responder à pergunta.",
        ),
        (
            "Incertezas e limites",
            "Estimando retrospectivo e condicional à redetecção\n2026 parcial; disponibilidade em tempo real não demonstrada\nFusões sem linhagem; dependência entre eventos\nExtensão observada ≠ área queimada física\nMeteorologia adiada após divergências de assets.",
            None,
            "Apresentar limitações sem esconder escopo de seleção.",
        ),
        (
            "Reprodutibilidade e FAIR",
            "Manifestos e SHA-256 verificados\nReprodução independente: 50 grupos de métricas + 110 comparações; diferenças máximas 0\nScripts e tabelas CSV/Parquet; fontes por tag/commit\nDados originais não são redistribuídos neste pacote.",
            None,
            "Mostrar cadeia de proveniência e arquivos reprodutíveis.",
        ),
        (
            "Conclusão e próximos passos",
            "Conclusão: desempenho depende do horizonte; treino Brasil foi melhor no teste comum MATOPIBA.\nNão atribuir a ganho puro de tamanho amostral.\nPróximos: revisão independente e relatório final; meteorologia em protocolo separado.\nPerguntas • 8 min",
            None,
            "Fechar respondendo à pergunta, depois reservar oito minutos.",
        ),
    ]
    for idx, (title, body, image_key, _note) in enumerate(slides, start=1):
        page = Page(name=f"slide{idx}", masterpagename="Default")
        add_textbox(page, title, "1.1cm", "0.7cm", "25.8cm", "1.1cm", title_style)
        add_textbox(
            page,
            body,
            "1.4cm",
            "2.1cm",
            "12.2cm" if image_key else "25cm",
            "10.5cm",
            body_style,
        )
        if image_key:
            add_slide_image(doc, page, figs[image_key], "14cm", "2cm", "12.8cm", "10.8cm")
        add_textbox(
            page,
            f"CAP-408-3 • Firegrowth • slide {idx}/14",
            "1.1cm",
            "14.5cm",
            "25.8cm",
            "0.5cm",
            small_style,
        )
        doc.presentation.addElement(page)
    doc.save(str(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reproduction")
    parser.add_argument("output")
    args = parser.parse_args()
    reproduction, output = Path(args.reproduction), Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("communication output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    metrics, paired, reproduction_manifest = load_inputs(reproduction)
    figures = output / "figures"
    figures.mkdir()
    paths = {
        "flow": figures / OUT_NAMES[0],
        "brazil": figures / OUT_NAMES[1],
        "matopiba": figures / OUT_NAMES[2],
        "transfer": figures / OUT_NAMES[3],
        "strata": figures / OUT_NAMES[4],
    }
    fig_flow(paths["flow"])
    fig_brazil(metrics, paths["brazil"])
    fig_matopiba(metrics, paths["matopiba"])
    fig_transfer(paired, paths["transfer"])
    fig_strata(metrics, paths["strata"])
    add_report(metrics, paired, paths, output / "Relatorio_BR08_Crescimento_Observado.docx")
    make_odp(paths, metrics, paired, output / "Apresentacao_BR08_Crescimento_Observado.odp")
    files = [p for p in output.rglob("*") if p.is_file()]
    manifest = {
        "title": "BR-08 comunicação do benchmark nacional",
        "input_reproduction_manifest_sha256": sha256(reproduction / "reproduction_manifest.json"),
        "reproduction_metrics_sha256": reproduction_manifest["output_hashes"][
            "independent_metrics.csv"
        ],
        "reproduction_paired_sha256": reproduction_manifest["output_hashes"][
            "independent_paired_comparisons.csv"
        ],
        "outputs": {
            str(p.relative_to(output)): {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(files)
        },
        "report_page_design": "10 explicit content pages; verify final rendering before submission",
        "presentation_slides": 14,
        "presentation_duration": "12 min + 8 min discussion per course instructions",
        "source_materials_overwritten": False,
        "disclosure": "working academic deliverables; data redistribution rights require separate confirmation",
    }
    (output / "package_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
