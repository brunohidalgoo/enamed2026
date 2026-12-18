# ==============================================================================
# OBSERVATÓRIO ENAMED 2025–2026 — VERSÃO STREAMLIT COMMUNITY CLOUD
# Autoria: Bruno José Hidalgo de Almeida
#   - Médico (UNINOVE — Turma 31, 2026)
#   - Bacharel em Ciências Atuariais (PUC-SP, 2021)
# ==============================================================================

import io
import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import gaussian_kde
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak
)

import streamlit as st

# ------------------------------------------------------------------------------
# CONSTANTES, PALETA E METADADOS
# ------------------------------------------------------------------------------
AUTOR_NOME = "Bruno José Hidalgo de Almeida"
AUTOR_CRED = "Médico (UNINOVE — Turma 31, 2026) | Bacharel em Ciências Atuariais (PUC-SP, 2021)"

NAVY = "#1B365D"
TEAL = "#2A6F97"
GOLD = "#D97706"
CRIMSON = "#B91C1C"
GREEN = "#15803D"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"

AREAS_MEDICAS = {
    1: ("Clínica Médica", 16),
    2: ("Pediatria", 15),
    3: ("Cirurgia Geral", 14),
    4: ("Ginecologia e Obstetrícia", 16),
    5: ("Med. Família e Comunidade", 13),
    6: ("Saúde Coletiva", 10),
    7: ("Saúde Mental", 10),
}

TEMPO_LABELS = {
    "A": "Menos de 1h",
    "B": "Entre 1h e 2h",
    "C": "Entre 3h e 4h",
    "D": "Entre 4h e 5h",
    "E": "5h (não terminou)",
}


# ------------------------------------------------------------------------------
# CARREGAMENTO ULTRALEVE (dados_cloud/*.csv.gz ~ 575 KB | ~0,2 s)
# ------------------------------------------------------------------------------
def carregar_dados_cloud(data_dir: str = None) -> dict:
    """Carrega a base pré-processada e compactada (.csv.gz) com baixíssimo uso de RAM."""
    if data_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(base_dir, "dados_cloud")

    cursos = pd.read_csv(os.path.join(data_dir, "cursos.csv.gz"))
    alunos = pd.read_csv(os.path.join(data_dir, "alunos_2026.csv.gz"))
    demais = pd.read_csv(os.path.join(data_dir, "demais_2026.csv.gz"))
    backtest = pd.read_csv(os.path.join(data_dir, "backtest_ies.csv.gz"))
    rasch_map = pd.read_csv(os.path.join(data_dir, "rasch_map.csv.gz"))

    cursos["CONSISTENTE_26"] = cursos["CONSISTENTE_26"].astype(bool)
    cursos["SIGLA_IES"] = cursos["SIGLA_IES"].fillna("")
    alunos["IS_CONCL"] = alunos["IS_CONCL"].astype(bool)
    alunos["CONSISTENTE_26"] = alunos["CONSISTENTE_26"].astype(bool)

    return {
        "cursos": cursos,
        "valid26": alunos,
        "demais": demais,
        "backtest_ies": backtest,
        "rasch_map": rasch_map,
    }


# ------------------------------------------------------------------------------
# MOTOR ANALÍTICO BAYESIANO (DiD Beta-Binomial & Intervalos de Credibilidade)
# ------------------------------------------------------------------------------
def simular_did_bayesiano(
    k_alvo_25: float, n_alvo_25: float, k_alvo_26: float, n_alvo_26: float,
    k_ctrl_25: float, n_ctrl_25: float, k_ctrl_26: float, n_ctrl_26: float,
    n_draws: int = 30000, seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    p_a25 = rng.beta(1.0 + max(k_alvo_25, 0), 1.0 + max(n_alvo_25 - k_alvo_25, 0), n_draws)
    p_a26 = rng.beta(1.0 + max(k_alvo_26, 0), 1.0 + max(n_alvo_26 - k_alvo_26, 0), n_draws)
    p_c25 = rng.beta(1.0 + max(k_ctrl_25, 0), 1.0 + max(n_ctrl_25 - k_ctrl_25, 0), n_draws)
    p_c26 = rng.beta(1.0 + max(k_ctrl_26, 0), 1.0 + max(n_ctrl_26 - k_ctrl_26, 0), n_draws)

    did_pp = ((p_a26 - p_a25) - (p_c26 - p_c25)) * 100.0
    return {
        "did_medio": float(np.mean(did_pp)),
        "ic_lo": float(np.percentile(did_pp, 2.5)),
        "ic_hi": float(np.percentile(did_pp, 97.5)),
        "prob_gt_0": float(np.mean(did_pp > 0) * 100.0),
        "alvo_25": float(k_alvo_25 / n_alvo_25 * 100.0),
        "alvo_26": float(k_alvo_26 / n_alvo_26 * 100.0),
        "ctrl_25": float(k_ctrl_25 / n_ctrl_25 * 100.0),
        "ctrl_26": float(k_ctrl_26 / n_ctrl_26 * 100.0),
    }


def intervalo_bayesiano_curso(k: float, n: float, n_draws: int = 30000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    p = rng.beta(1.0 + max(k, 0), 1.0 + max(n - k, 0), n_draws) * 100.0
    return {
        "lo95": float(np.percentile(p, 2.5)),
        "hi95": float(np.percentile(p, 97.5)),
        "p_f3": float(np.mean((p >= 60) & (p < 75)) * 100.0),
        "p_f4": float(np.mean((p >= 75) & (p < 90)) * 100.0),
        "p_f5": float(np.mean(p >= 90) * 100.0),
        "p_ge_75": float(np.mean(p >= 75) * 100.0),
    }


# ------------------------------------------------------------------------------
# GRÁFICOS INTERATIVOS (PLOTLY)
# ------------------------------------------------------------------------------
def fig_simulador_nota(nota_usuario: float, br_concl: pd.DataFrame, demais: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=br_concl["NT_GER"], histnorm="probability density", nbinsx=35,
        name="Concluintes 6º ano (Brasil)", marker_color=NAVY, opacity=0.55
    ))
    fig.add_trace(go.Histogram(
        x=demais["NT_GER"], histnorm="probability density", nbinsx=35,
        name="Médicos Já Formados (ENARE)", marker_color=TEAL, opacity=0.38
    ))
    fig.add_vline(x=60.0, line_dash="dash", line_color=CRIMSON, line_width=2,
                  annotation_text="Corte (60,0)", annotation_position="top left")
    fig.add_vline(x=nota_usuario, line_color=GOLD, line_width=3.5,
                  annotation_text=f"Nota escolhida: {nota_usuario:.1f}", annotation_position="top right")
    fig.update_layout(
        barmode="overlay", template="plotly_white", height=370,
        title="Onde essa nota se posiciona na distribuição real do Brasil?",
        xaxis_title="Nota Geral Equalizada (NT_GER — 0 a 100)",
        yaxis_title="Densidade de Participantes",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(t=65, b=40, l=40, r=20),
    )
    return fig


def fig_tempo_prova(br_concl: pd.DataFrame) -> go.Figure:
    df_t = br_concl[br_concl["CO_RS_I2"].isin(TEMPO_LABELS.keys())].copy()
    agg = df_t.groupby("CO_RS_I2").agg(
        N=("NT_GER", "count"),
        Media=("NT_GER", "mean"),
        PCP=("PROFICIENTE", lambda s: s.mean() * 100.0),
    ).reindex(list(TEMPO_LABELS.keys())).reset_index()
    agg["Tempo"] = agg["CO_RS_I2"].map(TEMPO_LABELS)
    cores = [TEAL, TEAL, GREEN, GOLD, CRIMSON]

    fig = go.Figure(go.Bar(
        x=agg["Tempo"], y=agg["PCP"], marker_color=cores,
        text=agg["PCP"].map(lambda v: f"{v:.1f}%"), textposition="outside",
        customdata=np.stack([agg["Media"], agg["N"]], axis=-1),
        hovertemplate="<b>%{x}</b><br>Proficientes: %{y:.1f}%<br>Nota Média: %{customdata[0]:.1f}<br>Alunos: %{customdata[1]:,}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_white", height=350, yaxis_range=[0, 92],
        title="Gestão de Tempo vs. Taxa de Proficiência (Concluintes Brasil)",
        yaxis_title="% de Alunos com Nota ≥ 60", xaxis_title="Tempo declarado para concluir a prova",
        margin=dict(t=55, b=40, l=40, r=20),
    )
    return fig


def fig_efeito_volume(comp_df: pd.DataFrame, co_curso_destaque: int) -> go.Figure:
    df_p = comp_df[comp_df["N_PART_2026"] >= 10].copy()
    df_p["VAR_N_CLIP"] = df_p["VAR_N_PCT"].clip(-85, 130)

    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, y0=0, x1=140, y1=50, fillcolor="rgba(21, 128, 61, 0.08)", line_width=0, layer="below")
    fig.add_annotation(x=75, y=43, text="QUADRANTE DE ELITE<br>(Cresceu turma + Subiu nota)",
                       showarrow=False, font=dict(color=GREEN, size=11, family="Arial Black"))

    for tipo, cor in [("Privada", TEAL), ("Pública", NAVY)]:
        sub = df_p[(df_p["TIPO_IES"] == tipo) & (df_p["CO_CURSO"] != co_curso_destaque)]
        fig.add_trace(go.Scatter(
            x=sub["VAR_N_CLIP"], y=sub["DELTA_PCP"], mode="markers",
            name=f"{tipo}s (n={len(sub)})",
            marker=dict(size=np.clip(np.sqrt(sub["N_PART_2026"]) * 1.1, 6, 18), color=cor, opacity=0.58,
                        line=dict(color="white", width=0.6)),
            text=sub["NOME_IES"] + " — " + sub["MUNICIPIO"] + "/" + sub["UF"],
            customdata=np.stack([sub["N_PART_2025"], sub["N_PART_2026"], sub["PCP_2025"], sub["PCP_2026"], sub["VAR_N_PCT"]], axis=-1),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Turma: %{customdata[0]:.0f} → %{customdata[1]:.0f} (%{customdata[4]:+.1f}%)<br>"
                "PCP: %{customdata[2]:.1f}% → %{customdata[3]:.1f}% (Δ %{y:+.1f} p.p.)<extra></extra>"
            ),
        ))

    slope, intercept = np.polyfit(df_p["VAR_N_CLIP"], df_p["DELTA_PCP"], 1)
    x_line = np.linspace(-80, 125, 60)
    r_sp, _ = stats.spearmanr(df_p["VAR_N_PCT"], df_p["DELTA_PCP"])
    fig.add_trace(go.Scatter(
        x=x_line, y=slope * x_line + intercept, mode="lines",
        name=f"Tendência (Spearman r = {r_sp:.2f})",
        line=dict(color=NAVY, dash="dash", width=2),
    ))

    dest = df_p[df_p["CO_CURSO"] == co_curso_destaque]
    if not dest.empty:
        row = dest.iloc[0]
        rotulo_curto = row["SIGLA_IES"] if row["SIGLA_IES"] else row["NOME_IES"][:22]
        fig.add_trace(go.Scatter(
            x=[row["VAR_N_CLIP"]], y=[row["DELTA_PCP"]], mode="markers+text",
            name=f"Destaque: {rotulo_curto}",
            marker=dict(size=18, color=GOLD, symbol="star", line=dict(color=NAVY, width=1.5)),
            text=[f"{rotulo_curto} ({row['VAR_N_PCT']:+.0f}% N | {row['DELTA_PCP']:+.1f} pp)"],
            textposition="top center", textfont=dict(color="#92400E", size=11),
            hovertemplate=(
                f"<b>{row['NOME_IES']} ({row['MUNICIPIO']})</b><br>"
                f"Turma: {row['N_PART_2025']:.0f} → {row['N_PART_2026']:.0f} ({row['VAR_N_PCT']:+.1f}%)<br>"
                f"PCP: {row['PCP_2025']:.1f}% → {row['PCP_2026']:.1f}% (Δ {row['DELTA_PCP']:+.1f} p.p.)<extra></extra>"
            ),
        ))

    fig.add_hline(y=0, line_color=SLATE, line_dash="dot", line_width=1)
    fig.add_vline(x=0, line_color=SLATE, line_dash="dot", line_width=1)
    fig.update_layout(
        template="plotly_white", height=460,
        title=f"Efeito Volume ({len(df_p)} cursos pareados): Variação da Turma vs. Salto de Proficiência (p < 0,0001)",
        xaxis_title="Variação no Nº de Concluintes Avaliados 2025 → 2026 (%)",
        yaxis_title="Variação na Proficiência — Δ PCP (p.p.)",
        xaxis_range=[-90, 140], yaxis_range=[-38, 48],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(t=75, b=45, l=50, r=20),
    )
    return fig


def fig_distribuicao_curso(alvo_c: pd.DataFrame, alvo_q: pd.DataFrame, br_c: pd.DataFrame, nome_curso: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=alvo_c["NT_GER"], histnorm="probability density", nbinsx=18,
        name=f"Concluintes 6º ano (n={len(alvo_c)} | Média {alvo_c['NT_GER'].mean():.1f})",
        marker_color=NAVY, opacity=0.76,
    ))
    if len(alvo_q) > 0:
        fig.add_trace(go.Histogram(
            x=alvo_q["NT_GER"], histnorm="probability density", nbinsx=18,
            name=f"Quartanistas 4º ano (n={len(alvo_q)} | Média {alvo_q['NT_GER'].mean():.1f})",
            marker_color=TEAL, opacity=0.45,
        ))
    xs = np.linspace(30, 100, 220)
    kde = gaussian_kde(br_c["NT_GER"].dropna(), bw_method=0.28)
    fig.add_trace(go.Scatter(
        x=xs, y=kde(xs), mode="lines",
        name=f"Referência Brasil Concluintes (Média {br_c['NT_GER'].mean():.1f})",
        line=dict(color=GOLD, width=3, dash="dash"),
    ))
    fig.add_vline(x=60.0, line_color=CRIMSON, line_width=2.2,
                  annotation_text="Corte Proficiência (60,0)", annotation_position="top right")
    fig.update_layout(
        barmode="overlay", template="plotly_white", height=400,
        title=f"Distribuição Individual de Notas (NT_GER) — {nome_curso}",
        xaxis_title="Nota Geral Equalizada (NT_GER — 0 a 100)",
        yaxis_title="Densidade de Estudantes",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(t=70, b=40, l=45, r=20),
    )
    return fig


def fig_areas_curso(df_areas: pd.DataFrame, nome_curso: str, uf_sigla: str) -> go.Figure:
    df_ord = df_areas.sort_values("Curso (%)", ascending=False)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_ord["Área"], y=df_ord["Curso (%)"], name=f"{nome_curso[:26]} (6º ano)",
        marker_color=NAVY, text=df_ord["Curso (%)"].map(lambda v: f"{v:.1f}%"), textposition="outside"
    ))
    fig.add_trace(go.Bar(x=df_ord["Área"], y=df_ord["Brasil (%)"], name="Brasil Concluintes", marker_color=GOLD))
    fig.add_trace(go.Bar(x=df_ord["Área"], y=df_ord["Públicas UF (%)"], name=f"Públicas {uf_sigla}", marker_color=TEAL))
    if df_ord["4º Ano (%)"].notna().any():
        fig.add_trace(go.Bar(x=df_ord["Área"], y=df_ord["4º Ano (%)"], name="Curso (4º ano)", marker_color="#CBD5E1"))
    fig.update_layout(
        barmode="group", template="plotly_white", height=420, yaxis_range=[0, 96],
        title="Desempenho Médio por Área Médica — Aplicação Regular (94 Itens Válidos)",
        yaxis_title="Percentual Médio de Acertos (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(t=70, b=50, l=45, r=20),
    )
    return fig


# ------------------------------------------------------------------------------
# GERADOR DE PDF EXECUTIVO EM MEMÓRIA (REPORTLAB)
# ------------------------------------------------------------------------------
def gerar_pdf_executivo_bytes(
    row_curso: pd.Series,
    alvo_c: pd.DataFrame,
    alvo_q: pd.DataFrame,
    br_c: pd.DataFrame,
    df_areas: pd.DataFrame,
    ic_bayes: dict,
) -> bytes:
    buf_g1 = io.BytesIO()
    fig, ax = plt.subplots(figsize=(8.8, 3.8), dpi=220)
    ax.set_facecolor(LIGHT_BG)
    bins = np.arange(30, 102, 4)
    ax.hist(alvo_c["NT_GER"], bins=bins, density=True, alpha=0.78, color=NAVY, edgecolor="white",
            label=f"Concluintes 6º ano (n={len(alvo_c)})")
    if len(alvo_q) > 0:
        ax.hist(alvo_q["NT_GER"], bins=bins, density=True, alpha=0.42, color=TEAL, edgecolor="white",
                label=f"Quartanistas 4º ano (n={len(alvo_q)})")
    xs = np.linspace(30, 100, 220)
    kde = gaussian_kde(br_c["NT_GER"].dropna(), bw_method=0.28)
    ax.plot(xs, kde(xs), color=GOLD, lw=2.2, ls="--", label="Brasil Concluintes (Ref.)")
    ax.axvline(60.0, color=CRIMSON, lw=1.8)
    ax.set_title(f"Distribuição de Desempenho (NT_GER) — {row_curso['NOME_IES']}", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_xlabel("Nota Geral Equalizada (0 a 100)", fontsize=8.5)
    ax.set_ylabel("Densidade", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(buf_g1, format="png", dpi=220)
    plt.close(fig)
    buf_g1.seek(0)

    buf_g2 = io.BytesIO()
    df_ord = df_areas.sort_values("Curso (%)", ascending=False)
    x = np.arange(len(df_ord))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.8, 3.8), dpi=220)
    ax.set_facecolor(LIGHT_BG)
    b1 = ax.bar(x - w, df_ord["Curso (%)"], w, color=NAVY, label="Curso (6º ano)")
    ax.bar(x, df_ord["Brasil (%)"], w, color=GOLD, label="Brasil Concluintes")
    ax.bar(x + w, df_ord["Públicas UF (%)"], w, color=TEAL, label=f"Públicas {row_curso['UF']}")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(df_ord["Área"], fontsize=7.5, rotation=14, ha="right")
    ax.set_ylim(0, 96)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title("Desempenho Médio por Área Médica — Aplicação Regular (94 Itens)", fontsize=10, fontweight="bold", color=NAVY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.5, ncol=3, loc="upper right", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(buf_g2, format="png", dpi=220)
    plt.close(fig)
    buf_g2.seek(0)

    pdf_buf = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buf, pagesize=A4,
        leftMargin=1.7 * cm, rightMargin=1.7 * cm,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
    )
    styles = getSampleStyleSheet()
    c_navy = colors.HexColor(NAVY)
    c_gold = colors.HexColor(GOLD)

    st_title = ParagraphStyle("T", parent=styles["Title"], textColor=c_navy, fontSize=16, leading=20, alignment=0)
    st_sub = ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=9, leading=12.5)
    st_h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=c_navy, fontSize=11.5, spaceBefore=10, spaceAfter=5)
    st_body = ParagraphStyle("B", parent=styles["Normal"], fontSize=9, leading=13, textColor=colors.HexColor("#1E293B"))

    pcp26 = row_curso["PCP_2026"]
    conc26 = int(row_curso["CONCEITO_2026"]) if pd.notna(row_curso["CONCEITO_2026"]) else "-"
    delta_txt = (
        f"Evolução 2025 → 2026: <b>{row_curso['PCP_2025']:.1f}% → {pcp26:.1f}% ({row_curso['DELTA_PCP']:+.1f} p.p.)</b> | "
        f"Turma: {int(row_curso['N_PART_2025'])} → {int(row_curso['N_PART_2026'])} ({row_curso['VAR_N_PCT']:+.1f}%)"
        if pd.notna(row_curso.get("PCP_2025", np.nan))
        else "Curso sem histórico pareado em 2025."
    )

    story = [
        Paragraph("OBSERVATÓRIO ENAMED 2026 — RELATÓRIO EXECUTIVO", st_title),
        Paragraph(
            f"<b>{row_curso['NOME_IES']}</b> — {row_curso['MUNICIPIO']}/{row_curso['UF']} (CO_CURSO: {int(row_curso['CO_CURSO'])})<br/>"
            f"Autoria: <b>{AUTOR_NOME}</b> — {AUTOR_CRED}",
            st_sub,
        ),
        Spacer(1, 0.35 * cm),
    ]

    kpi_rows = [
        ["CONCLUINTES (6º ANO)", "MÉDIA NT_GER", "PROFICIÊNCIA (≥60)", "CONCEITO EST. 2026"],
        [
            f"{int(row_curso['N_PART_2026'])}",
            f"{row_curso['MEDIA_2026']:.2f} (DP {row_curso['DP_2026']:.2f})",
            f"{pcp26:.1f}% (IC {ic_bayes['lo95']:.1f}–{ic_bayes['hi95']:.1f}%)",
            f"Conceito {conc26}",
        ],
    ]
    t_kpi = Table(kpi_rows, colWidths=[4.3 * cm, 4.3 * cm, 5.1 * cm, 3.8 * cm])
    t_kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_navy),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor(LIGHT_BG)),
        ("TEXTCOLOR", (0, 1), (-1, 1), c_navy),
        ("TEXTCOLOR", (3, 1), (3, 1), c_gold),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("FONTSIZE", (0, 1), (-1, 1), 10.5),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#CBD5E1")),
    ]))
    story.append(t_kpi)
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(delta_txt, st_body))
    if pd.notna(row_curso.get("DELTA_INTERNATO", np.nan)):
        story.append(Paragraph(
            f"Efeito Internato (4º → 6º ano): média saltou de <b>{row_curso['MEDIA_QUART_2026']:.2f}</b> para "
            f"<b>{row_curso['MEDIA_2026']:.2f}</b> (<b>+{row_curso['DELTA_INTERNATO']:.2f} pontos</b>).",
            st_body,
        ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(RLImage(buf_g1, width=17.4 * cm, height=7.5 * cm))
    story.append(Spacer(1, 0.35 * cm))
    story.append(RLImage(buf_g2, width=17.4 * cm, height=7.5 * cm))

    story.append(PageBreak())
    story.append(Paragraph("Detalhamento das 7 Áreas Médicas e Perfil Agregado (LGPD)", st_h2))
    tab_a = [["Área Médica", "Itens", "Curso (%)", "Brasil (%)", f"Públicas {row_curso['UF']} (%)", "Diff vs. BR"]]
    for _, r in df_areas.iterrows():
        tab_a.append([
            r["Área"], str(int(r["Itens"])), f"{r['Curso (%)']:.1f}%",
            f"{r['Brasil (%)']:.1f}%", f"{r['Públicas UF (%)']:.1f}%", f"{r['Diff vs. BR (p.p.)']:+.1f} p.p."
        ])
    t_areas = Table(tab_a, colWidths=[6.3 * cm, 1.5 * cm, 2.3 * cm, 2.3 * cm, 2.7 * cm, 2.4 * cm])
    t_areas.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_navy),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_areas)
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph(
        f"<b>Perfil Socioeconômico Agregado (ARQ5–ARQ23, nível do curso):</b> "
        f"Sexo feminino: <b>{row_curso['PCT_FEM']:.1f}%</b> | Idade média: <b>{row_curso['IDADE_MEDIA']:.1f} anos</b> | "
        f"FIES: <b>{row_curso['PCT_FIES']:.1f}%</b> | Renda familiar até 3 SM: <b>{row_curso['PCT_RENDA_ATE_3SM']:.1f}%</b> | "
        f"Estudo ≥8h/sem fora de aula: <b>{row_curso['PCT_ESTUDO_8H_MAIS']:.1f}%</b>.",
        st_body,
    ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        "<i>Nota de Governança (LGPD / Lei do Sinaes art. 5º, § 9º): os microdados do INEP impedem o cruzamento "
        "linha a linha entre notas individuais (ARQ3) e perfil socioeconômico (ARQ4–ARQ23). Todos os cruzamentos "
        "neste documento respeitam rigorosamente a granularidade oficial por código de curso (CO_CURSO).</i>",
        st_sub,
    ))

    doc.build(story)
    pdf_buf.seek(0)
    return pdf_buf.getvalue()


# ------------------------------------------------------------------------------
# INTERFACE STREAMLIT
# ------------------------------------------------------------------------------
@st.cache_data(show_spinner="Carregando base otimizada ENAMED 2025–2026...")
def get_dados_cached():
    return carregar_dados_cloud()


def render_app():
    st.set_page_config(
        page_title="Observatório ENAMED 2025–2026 | Bruno Hidalgo",
        page_icon="🩺",
        layout="wide",
    )

    with st.sidebar:
        st.markdown(f"### 🩺 Observatório ENAMED")
        st.markdown(f"**Autoria:**  \n{AUTOR_NOME}")
        st.caption(AUTOR_CRED)
        st.markdown("---")
        st.markdown(
            "**Sobre os dados:**\n"
            "- Microdados ENAMED 2026 (INEP/MEC)\n"
            "- Base histórica consolidada 2025\n"
            "- Modelo WLS / Bayesiano de Eficiência\n\n"
            "**Conformidade LGPD:**\n"
            "Nenhuma nota individual é cruzada com dados socioeconômicos, "
            "seguindo a arquitetura oficial do INEP (Lei do Sinaes, art. 5º, § 9º)."
        )

    st.markdown(
        f"""
        <div style="background:linear-gradient(90deg,{NAVY} 0%,{TEAL} 100%);padding:18px 24px;border-radius:10px;margin-bottom:16px;color:white;">
            <h2 style="margin:0;color:white;">🩺 Observatório ENAMED 2025–2026 — Macrodados & Microdados</h2>
            <p style="margin:6px 0 0 0;font-size:14px;opacity:0.93;">
                Do curioso ao reitor: curiosidades acessíveis, comparativo 2025 → 2026, backtest de eficiência e raio-X por faculdade.<br/>
                <b>Autoria:</b> {AUTOR_NOME} — {AUTOR_CRED}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dados = get_dados_cached()
    cursos = dados["cursos"]
    valid26 = dados["valid26"]
    demais = dados["demais"]
    backtest = dados["backtest_ies"]
    br_concl = valid26[(valid26["CONSISTENTE_26"]) & (valid26["IS_CONCL"])]
    br_quart = valid26[(valid26["CONSISTENTE_26"]) & (~valid26["IS_CONCL"])]

    aba1, aba2, aba3 = st.tabs([
        "🧭 1. Curiosidades do ENAMED (Modo Balcão)",
        "📊 2. Macrodados 2025 → 2026 & Eficiência (Modo Reitoria)",
        "🔬 3. Microdados por Faculdade & Exportar PDF",
    ])

    # ==========================================================================
    # ABA 1: MODO BALCÃO
    # ==========================================================================
    with aba1:
        st.subheader("O que os números oficiais do Brasil realmente mostram (sem economês)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Concluintes 6º ano", f"{br_concl['NT_GER'].mean():.2f} pts",
                  f"{br_concl['PROFICIENTE'].mean()*100:.1f}% proficientes")
        c2.metric("Médicos Já Formados", f"{demais['NT_GER'].mean():.2f} pts",
                  f"{demais['PROFICIENTE'].mean()*100:.1f}% proficientes (n={len(demais):,})")
        c3.metric("Prodígios do 4º ano (≥60)", f"{int(br_quart['PROFICIENTE'].sum()):,}",
                  f"{br_quart['PROFICIENTE'].mean()*100:.1f}% dos quartanistas | Máx {br_quart['NT_GER'].max():.1f}")
        c4.metric("Fácil vs. Pesadelo (TRI)", "99,1% vs. 9,6%", "Q6 mais fácil | Q41 mais difícil")

        st.info(
            "💡 **Desmistificando a nota (Modelo Rasch):** Diferente do ENEM, no ENAMED 2026 quem faz a mesma prova "
            "com o mesmo número de acertos válidos recebe exatamente a mesma nota (ex.: 60 acertos = 63,5 pontos; "
            "64 acertos = 67,3 pontos). Não existe 'peso secreto' penalizando quem errou uma questão específica."
        )

        st.markdown("### 🎯 Simulador: \"Onde essa nota ficaria no Brasil?\"")
        col_s1, col_s2 = st.columns([1, 2.2])
        with col_s1:
            nota_sim = st.slider("Arraste para simular uma nota (NT_GER):", 30.0, 100.0, 67.3, 0.5)
            perc_concl = float((br_concl["NT_GER"] < nota_sim).mean() * 100.0)
            perc_form = float((demais["NT_GER"] < nota_sim).mean() * 100.0)
            status = "✅ ACIMA do corte de proficiência (≥ 60)" if nota_sim >= 60.0 else "⚠️ ABAIXO do corte de proficiência (< 60)"
            st.markdown(f"**Status:** {status}")
            st.metric("Supera quantos % dos concluintes (6º ano)?", f"{perc_concl:.1f}%")
            st.metric("Supera quantos % dos médicos formados?", f"{perc_form:.1f}%")
            rmap = dados["rasch_map"]
            idx_near = (rmap["NT_GER"] - nota_sim).abs().idxmin()
            ac_equiv = int(rmap.loc[idx_near, "TOTAL_ACERTOS"])
            st.caption(f"Equivalente aproximado na aplicação regular: **~{ac_equiv} acertos de 94 questões válidas**.")
        with col_s2:
            st.plotly_chart(fig_simulador_nota(nota_sim, br_concl, demais), use_container_width=True)

        st.markdown("---")
        col_t1, col_t2 = st.columns([1.4, 1])
        with col_t1:
            st.plotly_chart(fig_tempo_prova(br_concl), use_container_width=True)
        with col_t2:
            st.markdown("#### ⏱️ O preço de estourar o relógio")
            st.write(
                "Quem terminou a prova em **3 a 4 horas** atingiu **75,8% de proficiência**. Já os estudantes que "
                "ficaram até o limite de **5 horas e não conseguiram terminar** caíram para **64,8%** — uma perda "
                "de 11 pontos percentuais diretamente ligada à gestão de tempo e fadiga."
            )
            st.markdown("#### 🩺 Recém-formado vs. Médico no mercado")
            st.write(
                "Os concluintes do 6º ano empatam — e ficam ligeiramente acima — dos mais de **60 mil médicos já "
                "formados** que fizeram a mesma prova visando residência médica (ENARE). A memória fresca das "
                "diretrizes e o ritmo do internato compensam anos de prática fora dos bancos acadêmicos."
            )

    # ==========================================================================
    # ABA 2: MACRODADOS 2025 -> 2026 & EFICIÊNCIA
    # ==========================================================================
    with aba2:
        comp = cursos[
            (cursos["CONSISTENTE_26"]) & (cursos["PCP_2025"].notna()) & (cursos["PCP_2026"].notna())
        ].copy()

        st.subheader("Comparativo 2025 → 2026: Efeito Volume, DiD Bayesiano e Eficiência")
        opcoes_comp = comp.sort_values("LABEL_BUSCA")["LABEL_BUSCA"].tolist()
        idx_def = next((i for i, lbl in enumerate(opcoes_comp) if "(Cód. 82224)" in lbl), 0)
        escolhido_m = st.selectbox("Selecione o curso destaque para análise 2025 → 2026:", opcoes_comp, index=idx_def, key="sel_macro")
        row_m = comp[comp["LABEL_BUSCA"] == escolhido_m].iloc[0]
        co_dest = int(row_m["CO_CURSO"])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Proficiência 2025 → 2026", f"{row_m['PCP_2026']:.1f}%", f"{row_m['DELTA_PCP']:+.1f} p.p. vs. 2025")
        k2.metric("Conceito 2025 → 2026", f"Nota {int(row_m['CONCEITO_2026'])}", f"Era Nota {int(row_m['CONCEITO_2025'])}")
        k3.metric("Concluintes Avaliados", f"{int(row_m['N_PART_2026'])}", f"{row_m['VAR_N_PCT']:+.1f}% (era {int(row_m['N_PART_2025'])})")
        delta_int = row_m["DELTA_INTERNATO"]
        k4.metric("Salto do Internato (4º→6º)", f"+{delta_int:.1f} pts" if pd.notna(delta_int) else "-", "Ganho médio na nota")

        st.plotly_chart(fig_efeito_volume(comp, co_dest), use_container_width=True)

        st.markdown("### 🧪 Teste Estatístico DiD (Diferença em Diferenças — Beta-Binomial)")
        ctrl_priv_br = comp[(comp["TIPO_IES"] == "Privada") & (comp["CO_CURSO"] != co_dest)]
        ctrl_uf = comp[(comp["UF"] == row_m["UF"]) & (comp["TIPO_IES"] == row_m["TIPO_IES"]) & (comp["CO_CURSO"] != co_dest)]
        ctrl_estavel = comp[(comp["VAR_N_PCT"] >= -10) & (comp["CO_CURSO"] != co_dest)]

        did_rows = []
        for nome_g, gdf in [
            ("Privadas Brasil (sem o curso)", ctrl_priv_br),
            (f"{row_m['TIPO_IES']}s de {row_m['UF']} (sem o curso)", ctrl_uf),
            ("Cursos sem corte forte de turma (ΔN ≥ -10%)", ctrl_estavel),
        ]:
            if len(gdf) > 0:
                res = simular_did_bayesiano(
                    row_m["N_PROF_2025"], row_m["N_PART_2025"],
                    row_m["N_PROF_2026"], row_m["N_PART_2026"],
                    gdf["N_PROF_2025"].sum(), gdf["N_PART_2025"].sum(),
                    gdf["N_PROF_2026"].sum(), gdf["N_PART_2026"].sum(),
                )
                did_rows.append({
                    "Grupo de Controle": nome_g,
                    "Controle 25 → 26": f"{res['ctrl_25']:.1f}% → {res['ctrl_26']:.1f}%",
                    "Ganho Controle": f"{res['ctrl_26'] - res['ctrl_25']:+.1f} p.p.",
                    "Excesso de Ganho (DiD)": f"{res['did_medio']:+.1f} p.p.",
                    "IC 95% (DiD)": f"[{res['ic_lo']:+.1f}; {res['ic_hi']:+.1f}]",
                    "Certeza Bayesiana (P > 0)": f"{res['prob_gt_0']:.2f}%",
                })
        st.dataframe(pd.DataFrame(did_rows), use_container_width=True, hide_index=True)

        st.markdown(f"### 🏙️ Concorrentes no Mesmo Município ({row_m['MUNICIPIO']}/{row_m['UF']})")
        locais = comp[comp["CO_MUNIC_CURSO"] == row_m["CO_MUNIC_CURSO"]].sort_values("PCP_2026", ascending=False)
        cols_loc = ["NOME_IES", "N_PART_2025", "N_PART_2026", "VAR_N_PCT", "PCP_2025", "PCP_2026", "DELTA_PCP", "CONCEITO_2025", "CONCEITO_2026"]
        tab_loc = locais[cols_loc].copy()
        tab_loc.columns = ["Instituição", "N 2025", "N 2026", "Var. Turma (%)", "PCP 2025 (%)", "PCP 2026 (%)", "Δ PCP (p.p.)", "Nota 25", "Nota 26"]
        st.dataframe(
            tab_loc.style.format({
                "N 2025": "{:.0f}", "N 2026": "{:.0f}", "Var. Turma (%)": "{:+.1f}%",
                "PCP 2025 (%)": "{:.1f}%", "PCP 2026 (%)": "{:.1f}%", "Δ PCP (p.p.)": "{:+.1f}",
                "Nota 25": "{:.0f}", "Nota 26": "{:.0f}",
            }),
            use_container_width=True, hide_index=True,
        )

        if not backtest.empty:
            st.markdown("---")
            st.markdown("### 🔮 Backtest do Modelo de Eficiência 2025 vs. Realizado em 2026")
            bt_clean = backtest.dropna(subset=["PCP_2025_MOD", "PCP_PREV_2025", "PCP_2026_W", "residuo_w"])
            r_prev, _ = stats.spearmanr(bt_clean["PCP_PREV_2025"], bt_clean["PCP_2026_W"])
            r_res, _ = stats.spearmanr(bt_clean["residuo_w"], bt_clean["DELTA_IES_PCP"])
            bord = bt_clean[bt_clean["borderline_3_4"] == 1]
            hit_bord = (bord["CONCEITO_2026_IES"] >= 4).mean() * 100.0 if len(bord) else 0.0

            b1, b2, b3 = st.columns(3)
            b1.metric("IES pareadas no Backtest", f"{len(bt_clean)} IES")
            b2.metric("Borderline 3/4 que viraram Nota 4+", f"{hit_bord:.1f}%", f"{int((bord['CONCEITO_2026_IES']>=4).sum())} de {len(bord)} IES")
            b3.metric("Reversão à Média (Resíduo 25 vs Δ26)", f"r = {r_res:.2f}", f"Previsão WLS vs 2026: r = {r_prev:.2f}")

            fig_bt = px.scatter(
                bt_clean, x="PCP_PREV_2025", y="PCP_2026_W", color="Categoria",
                size="N_2026", hover_name="Nome da IES*",
                hover_data={"PCP_2025_MOD": ":.1f", "PCP_2026_W": ":.1f", "rank_eficiencia": True, "N_2026": ":.0f"},
                title="Observado em 2026 (%) vs. Previsto pelo Modelo Estrutural WLS de 2025 (%)",
                labels={"PCP_PREV_2025": "Previsto pelo Modelo WLS 2025 (%)", "PCP_2026_W": "Realizado no ENAMED 2026 (%)"},
                template="plotly_white", height=440,
            )
            fig_bt.add_trace(go.Scatter(x=[35, 98], y=[35, 98], mode="lines", name="Linha 45° (Real = Previsto)",
                                        line=dict(color=SLATE, dash="dash")))
            st.plotly_chart(fig_bt, use_container_width=True)

    # ==========================================================================
    # ABA 3: MICRODADOS 2026 POR FACULDADE + GERADOR DE PDF
    # ==========================================================================
    with aba3:
        st.subheader("Raio-X Completo de Microdados 2026 — Qualquer Faculdade do Brasil")
        cursos_com_concl = cursos[cursos["N_PART_2026"].fillna(0) >= 2].sort_values("LABEL_BUSCA")
        lista_lbl = cursos_com_concl["LABEL_BUSCA"].tolist()
        idx_v = next((i for i, lbl in enumerate(lista_lbl) if "(Cód. 82224)" in lbl), 0)

        sel_micro = st.selectbox("Busque pelo nome da faculdade, município ou código e-MEC:", lista_lbl, index=idx_v, key="sel_micro")
        row_c = cursos_com_concl[cursos_com_concl["LABEL_BUSCA"] == sel_micro].iloc[0]
        co_sel = int(row_c["CO_CURSO"])

        if not bool(row_c["CONSISTENTE_26"]):
            st.warning(
                "⚠️ **Aviso de Governança:** Nesta instituição, a variável `NU_ANO_CURSO` no `ARQ3` diverge da "
                "contagem de concluintes do `ARQ1`. Interprete a separação entre 6º e 4º ano com cautela."
            )

        alvo_all = valid26[valid26["CO_CURSO"] == co_sel]
        alvo_c = alvo_all[alvo_all["IS_CONCL"]]
        alvo_q = alvo_all[~alvo_all["IS_CONCL"]]
        ic_b = intervalo_bayesiano_curso(row_c["N_PROF_2026"], row_c["N_PART_2026"])

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Concluintes Válidos", f"{int(row_c['N_PART_2026'])}")
        m2.metric("Média NT_GER", f"{row_c['MEDIA_2026']:.2f}", f"DP {row_c['DP_2026']:.2f} | Med {row_c['MEDIANA_2026']:.1f}")
        m3.metric("Proficiência (PCP ≥60)", f"{row_c['PCP_2026']:.1f}%", f"IC 95%: {ic_b['lo95']:.1f}–{ic_b['hi95']:.1f}%")
        m4.metric("Conceito Estimado", f"Nota {int(row_c['CONCEITO_2026'])}", f"P(≥75%): {ic_b['p_ge_75']:.1f}%")
        m5.metric("Salto 4º → 6º ano", f"+{row_c['DELTA_INTERNATO']:.1f} pts" if pd.notna(row_c["DELTA_INTERNATO"]) else "-",
                  f"4º ano: {row_c['MEDIA_QUART_2026']:.1f}" if pd.notna(row_c["MEDIA_QUART_2026"]) else "Sem 4º ano")

        st.plotly_chart(fig_distribuicao_curso(alvo_c, alvo_q, br_concl, row_c["NOME_IES"]), use_container_width=True)

        col_i1, col_i2 = st.columns(2)
        with col_i1:
            enare_sim = alvo_c[alvo_c["IN_USO_ENARE"] == 1]
            enare_nao = alvo_c[alvo_c["IN_USO_ENARE"] == 0]
            st.markdown("#### 🎯 Efeito Motivacional ENARE (dentro do ARQ3)")
            st.write(
                f"- **Usou nota no ENARE (n={len(enare_sim)}):** média **{enare_sim['NT_GER'].mean():.2f}** "
                f"({enare_sim['PROFICIENTE'].mean()*100:.1f}% proficientes)"
                if len(enare_sim) else "- Sem inscritos ENARE."
            )
            st.write(
                f"- **Não usou ENARE (n={len(enare_nao)}):** média **{enare_nao['NT_GER'].mean():.2f}** "
                f"({enare_nao['PROFICIENTE'].mean()*100:.1f}% proficientes)"
                if len(enare_nao) else "- Todos optaram pelo ENARE."
            )
        with col_i2:
            prat_sim = alvo_c[alvo_c["CO_RS_I9"] == "A"]
            prat_nao = alvo_c[alvo_c["CO_RS_I9"] == "B"]
            st.markdown("#### 🏥 Percepção das Atividades Práticas (CO_RS_I9)")
            st.write(
                f"- **Prática contribuiu — Sim (n={len(prat_sim)}):** média **{prat_sim['NT_GER'].mean():.2f}**"
                if len(prat_sim) else "- Sem respostas 'Sim'."
            )
            st.write(
                f"- **Prática contribuiu — Não (n={len(prat_nao)}):** média **{prat_nao['NT_GER'].mean():.2f}**"
                if len(prat_nao) else "- Sem respostas 'Não'."
            )

        uf_pub = br_concl[(br_concl["UF"] == row_c["UF"]) & (br_concl["TIPO_IES"] == "Pública")]
        if uf_pub.empty:
            uf_pub = br_concl[br_concl["TIPO_IES"] == "Pública"]

        rows_area = []
        for idx, (aname, max_q) in AREAS_MEDICAS.items():
            col = f"QT_ACERTO_AREA_{idx}"
            vc = alvo_c[alvo_c["IN_REAPLICACAO"] == 0][col].mean() / max_q * 100.0
            vq = alvo_q[alvo_q["IN_REAPLICACAO"] == 0][col].mean() / max_q * 100.0 if len(alvo_q) else np.nan
            bc = br_concl[br_concl["IN_REAPLICACAO"] == 0][col].mean() / max_q * 100.0
            pc = uf_pub[uf_pub["IN_REAPLICACAO"] == 0][col].mean() / max_q * 100.0
            rows_area.append({
                "Área": aname, "Itens": max_q,
                "Curso (%)": round(vc, 1), "4º Ano (%)": round(vq, 1) if pd.notna(vq) else np.nan,
                "Brasil (%)": round(bc, 1), "Públicas UF (%)": round(pc, 1),
                "Diff vs. BR (p.p.)": round(vc - bc, 1),
            })
        df_areas = pd.DataFrame(rows_area)
        st.plotly_chart(fig_areas_curso(df_areas, row_c["NOME_IES"], str(row_c["UF"])), use_container_width=True)
        st.dataframe(df_areas, use_container_width=True, hide_index=True)

        st.markdown("#### 👥 Perfil Socioeconômico Agregado do Curso (ARQ5–ARQ23 — LGPD)")
        st.caption("Estes arquivos reúnem concluintes + quartanistas no nível do curso, sem chave individual de ligação com a nota.")
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Sexo Feminino", f"{row_c['PCT_FEM']:.1f}%")
        p2.metric("Idade Média", f"{row_c['IDADE_MEDIA']:.1f} anos")
        p3.metric("Financiamento FIES", f"{row_c['PCT_FIES']:.1f}%")
        p4.metric("Renda até 3 SM", f"{row_c['PCT_RENDA_ATE_3SM']:.1f}%")
        p5.metric("Estudo ≥ 8h/sem", f"{row_c['PCT_ESTUDO_8H_MAIS']:.1f}%")

        st.markdown("---")
        st.markdown("### 📄 Gerar Relatório Executivo em PDF para esta Faculdade")
        if st.button("Gerar PDF Executivo Pronto para Envio", type="primary"):
            with st.spinner("Compilando gráficos e diagramando o PDF..."):
                pdf_bytes = gerar_pdf_executivo_bytes(row_c, alvo_c, alvo_q, br_concl, df_areas, ic_b)
            st.download_button(
                label=f"⬇️ Baixar PDF — {row_c['NOME_IES']} (Cód. {co_sel})",
                data=pdf_bytes,
                file_name=f"Relatorio_Executivo_ENAMED_2026_{co_sel}.pdf",
                mime="application/pdf",
            )


if __name__ == "__main__":
    render_app()
