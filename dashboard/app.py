import html
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google import genai

from rag import answer, load_kb

# ---------- 1. Page setup ----------
st.set_page_config(page_title="Caregiver Burden Explorer", page_icon=":material/favorite:", layout="wide")

# ---------- 2. Style (CSS): fonts and green header ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Inter:wght@400;500;600&display=swap');
html, body, .stMarkdown { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 3.2rem; max-width: 1200px; }

.hero { background: linear-gradient(135deg, #0F6E66 0%, #134E5E 100%);
        border-radius: 20px; padding: 2.2rem 2.4rem; color: white; margin-bottom: 1.4rem; }
.hero h1 { font-family: 'Fraunces', serif; font-size: 2.6rem; margin: 0 0 .4rem 0; color: white; }
.hero p  { font-size: 1.05rem; opacity: .9; margin: 0; max-width: 760px; }
.hero .tag { display: inline-block; background: rgba(255,255,255,.16); border-radius: 999px;
             padding: .25rem .8rem; font-size: .8rem; margin-bottom: .9rem; }
</style>
""", unsafe_allow_html=True)

# ---------- 3. Load data ----------
@st.cache_data
def load_data():
    info = pd.read_csv("data/topic_info.csv")
    labels = pd.read_csv("data/topic_labels.csv")
    docs = pd.read_csv("data/doc_topics.csv", dtype={"id": str})
    docs["month"] = pd.to_datetime(docs["month"] + "-01")
    themes = info[info["Topic"] != -1].merge(labels, on="Topic", how="left")
    return themes, docs

themes, docs = load_data()


@st.cache_data
def load_metrics():
    # Output of 05_model_evaluation.ipynb (C_v, NPMI and topic diversity of all three models)
    return pd.read_csv("data/evaluation_metrics.csv")

metrics = load_metrics()
model_cv = dict(zip(metrics["Model"], metrics["Coherence_Cv"]))

# ---------- 4. Header (hero) ----------
n_posts = len(docs)
start, end = docs["month"].min(), docs["month"].max()

st.markdown(f"""
<div class="hero">
  <div class="tag">r/dementia · {start:%b %Y} – {end:%b %Y} · BERTopic</div>
  <h1>Caregiver Burden Explorer</h1>
  <p>What do family caregivers of people with dementia struggle with most? We grouped
  {n_posts:,} de-identified Reddit posts into themes so the biggest burdens are easy to see.</p>
</div>
""", unsafe_allow_html=True)

# ---------- 5. Kad KPI ----------
st.markdown("""
<style>
.kpi { background: white; border: 1px solid #EDE6DC; border-radius: 16px;
       padding: 1.1rem 1.3rem; height: 100%; }
.kpi .label { color: #6B7680; font-size: .85rem; margin-bottom: .3rem; }
.kpi .value { font-family: 'Fraunces', serif; font-size: 2rem; color: #1E2A32; line-height: 1.1; }
.kpi .note  { color: #6B7680; font-size: .8rem; margin-top: .3rem; }
</style>
""", unsafe_allow_html=True)

top = themes.sort_values("Count", ascending=False).iloc[0]

kpis = [
    ("Posts analysed", f"{n_posts:,}", f"{start:%b %Y} to {end:%b %Y}"),
    ("Themes found", f"{len(themes)}", "discovered by BERTopic"),
    ("Topic coherence (C_v)", f"{model_cv['Tuned BERTopic']:.3f}",
     f"LDA baseline: {model_cv['Baseline LDA']:.3f}"),
    ("Biggest theme", top["Label"], f"{int(top['Count']):,} posts"),
]

for col, (label, value, note) in zip(st.columns(4), kpis):
    size = "1.25rem" if len(value) > 12 else "2rem"
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="value" style="font-size:{size}">{value}</div>'
                 f'<div class="note">{note}</div></div>', unsafe_allow_html=True)

# ---------- 6. Chart settings ----------
BURDEN_COLOURS = {
    "Emotional": "#257DE0",
    "Physical": "#F47230",
    "Financial": "#00A88A",
    "Social": "#E0A100",
    "Other": "#9C9C9C",
}
INK, MUTED, GRID = "#1E2A32", "#6B7680", "#E8E2D9"
CHART_CONFIG = {"displayModeBar": False}   # sembunyikan toolbar Plotly

themes["Burden"] = themes["Burden"].fillna("Other")

def style(fig, height=420):
    """Beri semua carta rupa yang sama."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=13),
        hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig

st.markdown("""
<style>
.section-title { font-family: 'Fraunces', serif; font-size: 1.45rem; margin: .6rem 0 .1rem 0; }
.section-sub   { color: #6B7680; margin-bottom: .6rem; }
.chip { display: inline-block; border-radius: 999px; padding: .2rem .7rem; font-size: .8rem;
        font-weight: 600; color: white; }
</style>
""", unsafe_allow_html=True)

# ---------- 7. Tabs ----------
st.write("")

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "Overview",
    "Explore a theme",
    "Caregiving journey",
    "Theme map",
    "Trends",
    "Ask",
    "BERTopic vs LDA",
    "Post Fact-Check"
])


# ---------- 8. Overview tab ----------
with tab1:
    st.markdown('<div class="section-title">What caregivers talk about most</div>'
                '<div class="section-sub">Themes ranked by number of posts, coloured by burden type.</div>',
                unsafe_allow_html=True)

    left, right = st.columns([2, 1])
    with left:
        pick = st.pills("Burden type", list(BURDEN_COLOURS), selection_mode="multi",
                        default=list(BURDEN_COLOURS)) or list(BURDEN_COLOURS)
    with right:
        n_show = st.slider("Themes to show", 5, len(themes), 15)

    view = themes[themes["Burden"].isin(pick)].nlargest(n_show, "Count").sort_values("Count")

    fig = go.Figure()
    for burden, colour in BURDEN_COLOURS.items():
        part = view[view["Burden"] == burden]
        if part.empty:
            continue
        fig.add_bar(y=part["Label"], x=part["Count"], orientation="h", name=burden,
                    marker=dict(color=colour, cornerradius=4), customdata=part["Keywords"],
                    hovertemplate="<b>%{y}</b><br>%{x:,} posts<br><i>%{customdata}</i><extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=view["Label"].tolist(), showgrid=False)
    fig.update_xaxes(title="Number of posts")
    fig.update_layout(bargap=0.3)
    st.plotly_chart(style(fig, max(380, 30 * len(view))), width="stretch", config=CHART_CONFIG)

    # share of each burden type
    share = themes.groupby("Burden")["Count"].sum().reindex(BURDEN_COLOURS).dropna()
    for col, (burden, count) in zip(st.columns(len(share)), share.items()):
        col.markdown(f'<span class="chip" style="background:{BURDEN_COLOURS[burden]}">{burden}</span>'
                     f'<div class="kpi" style="margin-top:.4rem; min-height:0">'
                     f'<div class="value" style="font-size:1.5rem">{count / share.sum():.0%}</div>'
                     f'<div class="note">{int(count):,} posts</div></div>', unsafe_allow_html=True)

# ---------- 9. Explore a theme tab ----------
@st.cache_data
def load_words():
    return pd.read_csv("data/topic_words.csv")

words = load_words()
label_of = dict(zip(themes["Topic"], themes["Label"]))

with tab2:
    order = themes.sort_values("Count", ascending=False)
    choice = st.selectbox("Choose a theme", order["Topic"], format_func=lambda t: label_of[t])
    row = order.set_index("Topic").loc[choice]
    colour = BURDEN_COLOURS[row["Burden"]]

    st.markdown(f'<div class="section-title">{row["Label"]}</div>'
                f'<span class="chip" style="background:{colour}">{row["Burden"]}</span>'
                f'&nbsp; <span class="section-sub">{int(row["Count"]):,} posts · '
                f'{row["Count"] / n_posts:.1%} of all posts</span>', unsafe_allow_html=True)
    st.write("")

    a, b = st.columns(2)
    with a:
        st.markdown("**Top keywords** (how strongly each word marks this theme)")
        w = words[words["Topic"] == choice].sort_values("Weight")
        fig = go.Figure(go.Bar(y=w["Word"], x=w["Weight"], orientation="h",
                               marker=dict(color=colour, cornerradius=4),
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_yaxes(showgrid=False)
        fig.update_xaxes(title="c-TF-IDF weight")
        st.plotly_chart(style(fig, 380), width="stretch", config=CHART_CONFIG)

    with b:
        st.markdown("**Share of each month's posts** (3-month average)")
        monthly = (docs[docs["Topic"] == choice].groupby("month").size()
                   / docs.groupby("month").size()).fillna(0).mul(100).reset_index(name="pct")
        monthly["pct"] = monthly["pct"].rolling(3, min_periods=1).mean()
        fig = go.Figure(go.Scatter(x=monthly["month"], y=monthly["pct"], mode="lines",
                                   line=dict(color=colour, width=2.5, shape="spline"),
                                   fill="tozeroy", fillcolor=colour + "22",
                                   hovertemplate="%{x|%b %Y}: %{y:.1f}% of posts<extra></extra>"))
        fig.update_yaxes(title="% of posts", rangemode="tozero")
        fig.update_xaxes(showgrid=False)
        st.plotly_chart(style(fig, 380), width="stretch", config=CHART_CONFIG)

    # Topic Coverage / Knowledge Base Coverage
    st.divider()
    st.subheader("Knowledge Base Coverage")

    st.caption(
        "Measures how well caregiver issues within the selected "
        "theme are addressed by verified reference sources."
    )

    coverage_path = Path("data/topic_coverage_scores.csv")

    if coverage_path.exists():

        coverage_data = pd.read_csv(coverage_path)

        selected_coverage = coverage_data[
            coverage_data["Topic"] == choice
        ]

        if not selected_coverage.empty:

            coverage_row = selected_coverage.iloc[0]

            coverage_pct = float(coverage_row["Coverage_Pct"])
            coverage_gap = 100 - coverage_pct

            evaluated = int(coverage_row["Evaluated_Items"])
            covered = int(coverage_row["Covered"])
            partly_covered = int(coverage_row["Partly_Covered"])
            not_covered = int(coverage_row["Not_Covered"])
            not_applicable = int(coverage_row["Not_Applicable"])

            evaluated = covered + partly_covered + not_covered
            total_sampled = evaluated + not_applicable

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Topic Coverage",
                f"{coverage_pct:.2f}%" if evaluated > 0 else "N/A"
            )

            c2.metric(
                "Coverage Gap",
                f"{coverage_gap:.2f}%" if evaluated > 0 else "N/A"
            )

            c3.metric(
                "Total Sampled Posts",
                total_sampled
            )

            c4.metric(
                "Evaluated Posts",
                evaluated
            )

            if evaluated > 0:
                st.progress(coverage_pct / 100)

            st.markdown("**Validation Breakdown**")

            v1, v2, v3, v4 = st.columns(4)

            v1.metric("Covered", covered)
            v2.metric("Partly Covered", partly_covered)
            v3.metric("Not Covered", not_covered)
            v4.metric("Not Applicable", not_applicable)

            validation_fig = go.Figure()

            for status, count, color in [
                ("Covered", covered, "#0D9488"),
                ("Partly Covered", partly_covered, "#E5A43A"),
                ("Not Covered", not_covered, "#CB6262"),
                ("Not Applicable", not_applicable, "#A3A3A3")
            ]:

                validation_fig.add_trace(
                    go.Bar(
                        name=status,
                        x=[count],
                        y=["Sampled Posts"],
                        orientation="h",
                        marker_color=color,
                        text=[count if count > 0 else ""],
                        textposition="inside",
                        hovertemplate=(
                            status + ": %{x} posts"
                            "<extra></extra>"
                        )
                    )
                )

            validation_fig.update_layout(
                barmode="stack",
                legend=dict(
                    orientation="h",
                    y=-0.3
                )
            )

            validation_fig.update_xaxes(
                title="Number of Sampled Posts",
                range=[0, total_sampled],
                dtick=max(1, total_sampled // 5)
            )

            validation_fig.update_yaxes(
                showticklabels=False,
                title=None
            )

            st.plotly_chart(
                style(validation_fig, 240),
                width="stretch",
                config=CHART_CONFIG
            )

            with st.expander("How is Topic Coverage calculated?"):

                st.markdown(
                    """
                    Each applicable sample post receives one score:

                    - **Covered:** 1.0
                    - **Partly Covered:** 0.5
                    - **Not Covered:** 0.0
                    - **Not Applicable:** Excluded from calculation
                    """
                )

                st.latex(
                    r"Coverage = "
                    r"\frac{Covered + (0.5 \times PartlyCovered)}"
                    r"{TotalSampled - NotApplicable} \times 100"
                )

                st.write(
                    f"Evaluated Posts = {total_sampled} - "
                    f"{not_applicable} = {evaluated}"
                )

                if evaluated > 0:

                    st.write(
                        f"({covered} + 0.5 × {partly_covered}) "
                        f"÷ {evaluated} × 100 "
                        f"= {coverage_pct:.2f}%"
                    )

                    st.write(
                        f"Coverage Gap = 100% - {coverage_pct:.2f}% "
                        f"= {coverage_gap:.2f}%"
                    )

                else:
                    st.info(
                        "Coverage cannot be calculated because "
                        "there are no applicable posts."
                    )

            st.info(
                f"Out of {total_sampled} sampled posts, "
                f"{evaluated} were evaluated and "
                f"{not_applicable} were excluded as Not Applicable. "
                "This score measures knowledge base coverage, "
                "not factual accuracy. Not Covered means that "
                "the validation agent did not find sufficient "
                "supporting evidence in the knowledge base. "
                "It does not necessarily mean the post is incorrect."
            )

        else:
            st.info(
                "No validation results available for this theme."
            )

    else:
        st.warning(
            "Topic coverage data is not available."
        )

    # De-identified Post Viewer           
    st.divider()
    st.subheader("Representative caregiver posts")

    st.caption(
        "Short, privacy-preserving summaries of caregiver "
        "discussions related to the selected theme."
    )

    summary_path = Path("data/post_summaries.csv")

    if summary_path.exists():
        post_summaries = pd.read_csv(summary_path)

        selected_posts = post_summaries[
            post_summaries["Topic"] == choice
        ]

        if selected_posts.empty:
            st.info("No reviewed summaries available for this theme.")
        else:
            for i, summary in enumerate(
                selected_posts["Summary"].head(3), start=1
            ):
                with st.container(border=True):
                    st.markdown(f"**Sample {i}**")
                    st.text(str(summary))

    else:
        st.info("Reviewed post summaries will be available soon.")

    st.caption(
        "Summaries are paraphrased to protect caregiver privacy. "
        "Original post identifiers and personal details are not displayed."
    )

# ---------- 10. Caregiving journey tab ----------
st.markdown("""
<style>
.jrow { display: flex; gap: 1rem; position: relative; padding-bottom: 1.1rem; }
.jrow:not(.last)::before { content: ""; position: absolute; left: 15px; top: 34px; bottom: 0;
                           width: 2px; background: #D9D0C3; }
.dot { flex: 0 0 32px; height: 32px; border-radius: 50%; background: #0F6E66; color: white;
       font-weight: 600; display: flex; align-items: center; justify-content: center; z-index: 1; }
.jbody { flex: 1; background: white; border: 1px solid #EDE6DC; border-radius: 14px; padding: .8rem 1.1rem; }
.jhead { display: flex; justify-content: space-between; align-items: baseline; }
.jname { font-family: 'Fraunces', serif; font-size: 1.15rem; }
.jcount { color: #6B7680; font-size: .9rem; }
.meter { background: #F2EDE6; border-radius: 999px; height: 6px; margin: .5rem 0 .6rem 0; }
.meter div { background: #0F6E66; border-radius: 999px; height: 6px; }
.tchip { display: inline-block; background: #F2EDE6; border-radius: 999px;
         padding: .15rem .65rem; font-size: .8rem; margin: .15rem .2rem .15rem 0; }
.throughout { background: white; border: 1px dashed #CFC6B8; border-radius: 16px;
              padding: 1rem 1.2rem; margin-top: 1rem; }
.throughout .chip { margin: .2rem .3rem .2rem 0; }
</style>
""", unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="section-title">The caregiving journey</div>'
                '<div class="section-sub">Themes grouped into the stages a family caregiver often goes through. '
                'The stages are our group\'s interpretation of each theme\'s content: posts come from many '
                'different people, so this is not one person\'s path.</div>', unsafe_allow_html=True)

    stages = pd.read_csv("data/journey_stages.csv")
    j = themes.merge(stages, on="Topic", how="left").fillna({"Stage": "Throughout the journey"})
    path = sorted(s for s in j["Stage"].unique() if s != "Throughout the journey")
    biggest = j[j["Stage"].isin(path)].groupby("Stage")["Count"].sum().max()

    rows = []
    for i, stage in enumerate(path):
        part = j[j["Stage"] == stage].sort_values("Count", ascending=False)
        total = int(part["Count"].sum())
        bar = max(2, round(100 * total / biggest))
        number, name = stage.split(". ", 1)
        chips = "".join(f'<span class="tchip">{html.escape(label)}</span>' for label in part["Label"])
        last = " last" if i == len(path) - 1 else ""
        rows.append(f'<div class="jrow{last}"><div class="dot">{number}</div><div class="jbody">'
                    f'<div class="jhead"><span class="jname">{html.escape(name)}</span>'
                    f'<span class="jcount">{total:,} posts</span></div>'
                    f'<div class="meter"><div style="width:{bar}%"></div></div>'
                    f'<div>{chips}</div></div></div>')
    st.markdown("".join(rows), unsafe_allow_html=True)

    rest = j[j["Stage"] == "Throughout the journey"].sort_values("Count", ascending=False)
    chips = "".join(f'<span class="chip" style="background:{BURDEN_COLOURS[b]}">{html.escape(l)} · {c:,}</span>'
                    for l, b, c in zip(rest["Label"], rest["Burden"], rest["Count"]))
    st.markdown(f'<div class="throughout"><b>Throughout the journey</b>'
                f'<div style="margin-top:.5rem">{chips}</div></div>', unsafe_allow_html=True)
# ---------- 11. Theme map tab ----------
with tab4:
    st.markdown('<div class="section-title">How the themes relate</div>'
                '<div class="section-sub">Each bubble is a theme; bigger bubbles have more posts. '
                'Themes that sit close together are discussed in similar ways.</div>', unsafe_allow_html=True)

    tmap = themes.merge(pd.read_csv("data/topic_map.csv"), on="Topic")

    fig = go.Figure()
    for burden, colour in BURDEN_COLOURS.items():
        part = tmap[tmap["Burden"] == burden]
        if part.empty:
            continue
        fig.add_scatter(x=part["x"], y=part["y"], mode="markers", name=burden,
                        marker=dict(size=part["Count"], sizemode="area",
                                    sizeref=2 * tmap["Count"].max() / 70 ** 2, sizemin=6,
                                    color=colour, opacity=0.75, line=dict(color="white", width=2)),
                        customdata=part[["Label", "Count", "Keywords"]],
                        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]:,} posts"
                                      "<br><i>%{customdata[2]}</i><extra></extra>")

    biggest = tmap["Count"].max()
    for _, r in tmap.nlargest(8, "Count").iterrows():
        radius = 35 * (r["Count"] / biggest) ** 0.5
        fig.add_annotation(x=r["x"], y=r["y"], text=r["Short"], showarrow=False,
                           yshift=radius + 10, font=dict(size=11, color=INK),
                           bgcolor="rgba(251,249,246,0.85)", borderpad=2)

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(style(fig, 560), width="stretch", config=CHART_CONFIG)
    # ---------- 12. Trends tab ----------
with tab5:
    st.markdown('<div class="section-title">How themes change over time</div>'
                '<div class="section-sub">Share of each quarter\'s posts that belong to a theme. '
                'Darker means the theme was talked about more in that quarter.</div>',
                unsafe_allow_html=True)

    n_rows = st.slider("Themes", 5, len(themes), 15, key="heat_rows")
    keep = themes.nlargest(n_rows, "Count")["Topic"].tolist()

    q = docs.assign(quarter=docs["month"].dt.to_period("Q").astype(str))
    totals = q.groupby("quarter").size()
    grid = (q[q["Topic"].isin(keep)]
            .groupby(["Topic", "quarter"]).size()
            .div(totals, level="quarter").mul(100)
            .unstack(fill_value=0)
            .reindex(keep))

    fig = go.Figure(go.Heatmap(
        z=grid.values, x=grid.columns, y=[label_of[t] for t in grid.index],
        colorscale=[[0, "#F2EDE6"], [0.5, "#5FA8A0"], [1, "#0B4F4A"]],
        colorbar=dict(title="% posts", thickness=12),
        xgap=2, ygap=2,
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.1f}% of posts<extra></extra>"))
    years = [c for c in grid.columns if c.endswith("Q1")]
    fig.update_xaxes(showgrid=False, tickvals=years, ticktext=[c[:4] for c in years])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    st.plotly_chart(style(fig, max(380, 30 * n_rows)), width="stretch", config=CHART_CONFIG)
    st.caption("The last quarter is partial (data ends 27 Nov 2026).")

# ---------- 13. Ask tab (RAG) ----------
@st.cache_resource
def get_rag():
    index, chunks, model = load_kb()
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    return index, chunks, model, client


with tab6:
    st.markdown('<div class="section-title">Ask the verified sources</div>'
                '<div class="section-sub">Answers are written only from 54 documents by WHO, NIA, NHS, '
                'the Alzheimer\'s Association, the Malaysian Ministry of Health, DemCARE and ADFM. '
                'Each answer lists the sources it used.</div>', unsafe_allow_html=True)

    with st.form("ask"):
        question = st.text_input("Your question",
                                 placeholder="My mother refuses to take her medicine. What can I do?")
        sent = st.form_submit_button("Ask")

    if sent and question.strip():
        index, chunks, model, client = get_rag()
        with st.spinner("Searching the verified sources..."):
            text, hits = answer(question, index, chunks, model, client)
        st.markdown(text)

        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
        cited = [(n, hits[n - 1]) for n in used if 1 <= n <= len(hits)]
        if cited:
            st.markdown("**Sources**")
            for n, h in cited:
                with st.expander(f"[{n}] {h['organisation']} ({h['year']}). {h['title']}"):
                    st.markdown(f"[Open source]({h['url']})")
                    st.caption(h["chunk"])

    st.caption("For information only, not medical advice. Speak to a doctor about medical decisions.")

# ---------- Tab 7: BERTopic vs LDA ----------

with tab7:
    st.header("BERTopic vs LDA Comparison")

    st.caption(
        "Comparative evaluation of topic modelling approaches "
        "for dementia caregiver discussions."
    )

    # Load evaluation results (05_model_evaluation.ipynb)
    comparison = metrics.rename(columns={
        "Coherence_Cv": "Cv_Coherence",
        "Coherence_NPMI": "NPMI_Coherence",
    })[["Model", "Num_Topics", "Cv_Coherence", "NPMI_Coherence", "Topic_Diversity"]]

    lda_topics = pd.read_csv(
        "data/lda_topics_tuned.csv"
    )

    tuning_grid = pd.read_csv(
        "data/lda_sklearn_tuning_grid.csv"
    )

    bertopic_result = comparison.loc[
        comparison["Model"] == "Tuned BERTopic"
    ].iloc[0]

    lda_result = comparison.loc[
        comparison["Model"] == "Tuned LDA"
    ].iloc[0]

    baseline_lda = comparison.loc[
        comparison["Model"] == "Baseline LDA"
    ].iloc[0]

    # Summary cards
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "BERTopic Topics",
        int(bertopic_result["Num_Topics"])
    )

    col2.metric(
        "LDA Topics",
        int(lda_result["Num_Topics"])
    )

    col3.metric(
        "LDA Configurations",
        len(tuning_grid)
    )

    # Document Coverage
    st.divider()
    st.subheader("Document Coverage")

    st.caption(
        "Document assignments included in the "
        "topic modelling comparison."
    )

    # Load document-level assignments
    coverage_lda = pd.read_csv(
        "data/lda_doc_topics_tuned.csv", dtype={"id": str}
    )

    coverage_bert = pd.read_csv(
        "data/doc_topics.csv", dtype={"id": str}
    )

    # Calculate document counts
    total_documents = len(coverage_bert)

    bert_assigned = (
        coverage_bert["Topic"] >= 0
    ).sum()

    lda_valid = coverage_lda[
        (coverage_lda["Topic"] >= 0)
        & coverage_lda["Probability"].notna()
    ]

    lda_assigned = len(lda_valid)

    lda_unassigned = (
        coverage_lda["Topic"] == -1
    ).sum()

    # Match valid document assignments
    coverage_matched = lda_valid[["id"]].merge(
        coverage_bert.loc[
            coverage_bert["Topic"] >= 0, ["id"]
        ],
        on="id",
        how="inner",
        validate="one_to_one"
    )

    matched_documents = len(coverage_matched)

    coverage_percentage = (
        matched_documents / total_documents
    ) * 100

    # Display metrics
    cov1, cov2, cov3, cov4 = st.columns(4)

    cov1.metric(
        "Original Documents",
        f"{total_documents:,}"
    )

    cov2.metric(
        "BERTopic Assigned",
        f"{bert_assigned:,}"
    )

    cov3.metric(
        "LDA Assigned",
        f"{lda_assigned:,}"
    )

    cov4.metric(
        "LDA Unassigned",
        f"{lda_unassigned:,}"
    )

    st.metric(
        "Topic Overlap Document Coverage",
        f"{coverage_percentage:.2f}%"
    )

    st.progress(
        float(coverage_percentage / 100)
    )

    st.info(
        f"{lda_unassigned} documents had no usable words after LDA "
        "pre-processing, so LDA could not assign them a topic. They are "
        "excluded from the topic overlap analysis only. "
        f"The overlap analysis includes "
        f"{matched_documents:,} matched documents, "
        f"representing {coverage_percentage:.2f}% "
        "of the original dataset."
    )

    # Section 1: Model performance
    st.divider()
    st.subheader("Model Performance Comparison")

    st.caption(
        "Comparison of baseline LDA, tuned LDA "
        "and tuned BERTopic, from 05_model_evaluation. "
        "All three models are scored on their top 10 words per topic, "
        "over the same 36,782 posts."
    )

    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch",
        column_config={
            "Model": "Model",
            "Num_Topics": "Number of Topics",
            "Cv_Coherence": st.column_config.NumberColumn(
                "C_v Coherence",
                format="%.4f"
            ),
            "NPMI_Coherence": st.column_config.NumberColumn(
                "NPMI Coherence",
                format="%.4f"
            ),
            "Topic_Diversity": st.column_config.NumberColumn(
                "Topic Diversity",
                format="%.4f"
            )
        }
    )

    model_colours = {
        "Baseline LDA": "#9CA3AF",
        "Tuned LDA": "#E6A23C",
        "Tuned BERTopic": "#0D9488"
    }

    def metric_bar(column, title, y_max):
        """Bar chart of one evaluation metric for the three models."""
        fig_metric = px.bar(
            comparison,
            x="Model",
            y=column,
            color="Model",
            color_discrete_map=model_colours,
            text=column,
            title=title
        )
        fig_metric.update_traces(
            texttemplate="%{y:.4f}",
            textposition="outside",
            cliponaxis=False
        )
        fig_metric.update_layout(
            showlegend=False,
            xaxis_title=None,
            yaxis_title=title,
            height=400
        )
        fig_metric.update_yaxes(range=[0, y_max])
        st.plotly_chart(fig_metric, width="stretch", config=CHART_CONFIG)

    chart_cv, chart_npmi, chart_div = st.columns(3)

    # C_v coherence chart
    with chart_cv:
        metric_bar("Cv_Coherence", "C_v Coherence", 0.65)
        st.caption(
            "C_v (Gensim, sliding window): how often the top "
            "words of a topic appear near each other. Higher is better."
        )

    # NPMI coherence chart
    with chart_npmi:
        metric_bar("NPMI_Coherence", "NPMI Coherence",
                   comparison["NPMI_Coherence"].max() * 1.25)
        st.caption(
            "NPMI: how strongly the top words of a topic "
            "appear in the same posts. Higher is better."
        )

    # Topic diversity chart
    with chart_div:
        metric_bar("Topic_Diversity", "Topic Diversity", 1)
        st.caption(
            "Share of unique words among all topics' top words. "
            "Higher means less repetition across topics."
        )

    # Performance interpretation
    def change(metric):
        """Percentage change of tuned LDA relative to baseline LDA."""
        return (lda_result[metric] - baseline_lda[metric]) / baseline_lda[metric] * 100

    best_cv = comparison.loc[comparison["Cv_Coherence"].idxmax()]
    best_npmi = comparison.loc[comparison["NPMI_Coherence"].idxmax()]
    best_div = comparison.loc[comparison["Topic_Diversity"].idxmax()]
    lowest_div = comparison.loc[comparison["Topic_Diversity"].idxmin()]

    st.markdown("#### Key Findings")

    if best_cv["Model"] == best_npmi["Model"]:
        coherence_line = (
            f"- **{best_cv['Model']}** has the highest coherence on both measures: "
            f"C_v {best_cv['Cv_Coherence']:.4f} and NPMI {best_npmi['NPMI_Coherence']:.4f}.\n"
        )
    else:
        coherence_line = (
            f"- **{best_cv['Model']}** has the highest C_v coherence "
            f"({best_cv['Cv_Coherence']:.4f}) and **{best_npmi['Model']}** "
            f"the highest NPMI coherence ({best_npmi['NPMI_Coherence']:.4f}).\n"
        )

    st.markdown(
        coherence_line +
        f"- **{best_div['Model']}** has the highest topic diversity "
        f"({best_div['Topic_Diversity']:.4f}); **{lowest_div['Model']}** has the "
        f"lowest ({lowest_div['Topic_Diversity']:.4f}), so its topics share more "
        "common words such as *mom*, *dad* and *dementia*.\n"
        f"- Tuning LDA raised NPMI by {change('NPMI_Coherence'):+.1f}% and diversity "
        f"by {change('Topic_Diversity'):+.1f}%, but C_v changed by "
        f"{change('Cv_Coherence'):+.1f}%.\n"
        "- BERTopic gives the most coherent topics; LDA gives more distinct topics."
    )


    # Section 2: LDA Topic Explorer
    st.divider()

    st.subheader("LDA Topic Explorer")

    st.caption(
        "Explore the themes discovered by the tuned LDA model, "
        "including topic keywords, post counts and coherence scores."
    )

    # Sort topics by number of posts
    lda_order = lda_topics.sort_values(
        "Count",
        ascending=False
    )

    # Map topic IDs to topic labels
    lda_label_of = dict(
        zip(lda_topics["Topic"], lda_topics["Label"])
    )

    # Interactive topic selection
    lda_choice = st.selectbox(
        "Choose an LDA topic",
        options=lda_order["Topic"].tolist(),
        format_func=lambda t: lda_label_of[t],
        key="lda_topic_selector"
    )

    # Retrieve selected topic information
    lda_selected = lda_topics.loc[
        lda_topics["Topic"] == lda_choice
    ].iloc[0]

    st.markdown(
        f"#### {lda_selected['Label']}"
    )

    # Selected topic metrics
    lda_col1, lda_col2, lda_col3 = st.columns(3)

    lda_col1.metric(
        "Topic ID",
        int(lda_selected["Topic"])
    )

    lda_col2.metric(
        "Number of Posts",
        f"{int(lda_selected['Count']):,}"
    )

    lda_col3.metric(
        "NPMI Coherence",
        f"{lda_selected['NPMI']:.4f}"
    )

    # Display topic keywords
    st.markdown("#### Top Keywords")

    lda_keywords = [
        word.strip()
        for word in str(
            lda_selected["Top_Words"]
        ).split(",")
        if word.strip()
    ]

    keyword_html = " ".join(
        f'<span style="'
        f'display:inline-block;'
        f'background-color:#E3F2EF;'
        f'color:#12695D;'
        f'padding:6px 12px;'
        f'border-radius:15px;'
        f'margin:4px;'
        f'font-size:14px;">'
        f'{html.escape(word)}</span>'
        for word in lda_keywords
    )

    st.markdown(
        keyword_html,
        unsafe_allow_html=True
    )

    # LDA topic distribution
    st.markdown("#### LDA Topic Distribution")

    st.caption(
        "Distribution of posts across all LDA topics. "
        "The selected topic is highlighted in teal."
    )

    lda_distribution = lda_order.copy()

    lda_distribution["Selection"] = (
        lda_distribution["Topic"].apply(
            lambda t: "Selected Topic"
            if t == lda_choice
            else "Other Topics"
        )
    )

    fig_lda_distribution = px.bar(
        lda_distribution,
        x="Count",
        y="Label",
        orientation="h",
        color="Selection",
        color_discrete_map={
            "Selected Topic": "#0D9488",
            "Other Topics": "#E6A23C"
        },
        hover_data={
            "Topic": True,
            "Count": True,
            "NPMI": ":.4f",
            "Selection": False
        }
    )

    fig_lda_distribution.update_layout(
        height=850,
        xaxis_title="Number of Posts",
        yaxis_title=None,
        showlegend=False,
        margin=dict(l=10, r=20, t=20, b=20)
    )

    fig_lda_distribution.update_yaxes(
        categoryorder="total ascending"
    )

    st.plotly_chart(
        fig_lda_distribution,
        width="stretch",
        config=CHART_CONFIG
    )

    # Complete LDA topic information
    with st.expander(f"View All {len(lda_topics)} LDA Topics"):

        st.dataframe(
            lda_order,
            hide_index=True,
            width="stretch",
            column_config={
                "Topic": "Topic ID",
                "Label": "Topic Label",
                "Count": "Number of Posts",
                "Top_Words": "Top Keywords",
                "NPMI": st.column_config.NumberColumn(
                    "NPMI Coherence",
                    format="%.4f"
                )
            }
        )

        
    # Section 3: Topic Overlap Heatmap
    st.divider()

    st.subheader("BERTopic and LDA Topic Overlap")

    st.caption(
        "Explore how the same Reddit posts are assigned "
        "to different topics by BERTopic and LDA."
    )

    # Load overlap matrix
    overlap_df = pd.read_csv(
        "data/lda_bertopic_overlap_tuned.csv"
    )

    overlap_matrix = overlap_df.set_index("LDA_Topic")

    # Load BERTopic labels
    bertopic_labels = pd.read_csv(
        "data/topic_labels.csv"
    )

    bertopic_label_map = dict(
        zip(
            bertopic_labels["Topic"].astype(str),
            bertopic_labels["Label"]
        )
    )

    lda_overlap_labels = [
        f"LDA {t}: {lda_label_of[int(t)]}"
        for t in overlap_matrix.index
    ]

    bertopic_overlap_labels = [
        f"BERTopic {t}: {bertopic_label_map.get(str(t), str(t))}"
        for t in overlap_matrix.columns
    ]

    # Choose display mode
    overlap_mode = st.radio(
        "Display overlap as",
        ["Post Count", "Percentage within LDA Topic"],
        horizontal=True,
        key="overlap_display_mode"
    )

    if overlap_mode == "Post Count":

        overlap_values = overlap_matrix.copy()
        colour_label = "Shared Posts"
        hover_format = "%{z:,.0f}"

    else:

        overlap_values = overlap_matrix.div(
            overlap_matrix.sum(axis=1).replace(0, float("nan")),
            axis=0
        ).mul(100).fillna(0)

        colour_label = "Percentage (%)"
        hover_format = "%{z:.2f}%"

    # Prepare full labels for hover information
    hover_labels = [
        [
            f"{lda_name}<br>{bertopic_name}"
            for bertopic_name in bertopic_overlap_labels
        ]
        for lda_name in lda_overlap_labels
    ]

    # Interactive heatmap
    fig_overlap = go.Figure(
        data=go.Heatmap(
            z=overlap_values.values,
            x=[
                f"B{t}"
                for t in overlap_matrix.columns
            ],
            y=[
                f"LDA {t}"
                for t in overlap_matrix.index
            ],
            customdata=hover_labels,
            colorscale=[
                [0, "#F0F9F7"],
                [0.25, "#B5DED5"],
                [0.50, "#65B8AA"],
                [0.75, "#0D9488"],
                [1, "#134E5E"]
            ],
            colorbar=dict(
                title=colour_label
            ),
            hovertemplate=(
                "%{customdata}<br>"
                + colour_label
                + ": "
                + hover_format
                + "<extra></extra>"
            )
        )
    )

    fig_overlap.update_layout(
        height=700,
        xaxis_title="BERTopic Topic ID",
        yaxis_title="LDA Topic ID",
        margin=dict(l=10, r=20, t=20, b=20)
    )

    fig_overlap.update_yaxes(
        autorange="reversed"
    )

    fig_overlap.update_xaxes(
        type="category",
        tickangle=-45,
        dtick=1
    )

    st.plotly_chart(
        fig_overlap,
        width="stretch",
        config=CHART_CONFIG
    )

    st.caption(
        "Darker cells indicate higher overlap. "
        "Hover over a cell to view both topic labels "
        "and their shared document assignments."
    )

    # Detailed overlap explorer
    st.markdown("#### Explore Topic Overlap")

    overlap_choice = st.selectbox(
        "Choose an LDA topic to compare",
        options=lda_order["Topic"].tolist(),
        format_func=lambda t: lda_label_of[t],
        key="lda_overlap_selector"
    )

    selected_overlap = overlap_matrix.loc[
        overlap_choice
    ]

    overlap_detail = pd.DataFrame({
        "BERTopic_ID": selected_overlap.index,
        "Shared_Posts": selected_overlap.values
    })

    overlap_detail["BERTopic_Label"] = (
        overlap_detail["BERTopic_ID"]
        .map(bertopic_label_map)
    )

    total_shared = overlap_detail["Shared_Posts"].sum()

    overlap_detail["Percentage"] = (
        overlap_detail["Shared_Posts"]
        / max(total_shared, 1)
        * 100
    )

    overlap_detail = overlap_detail.sort_values(
        "Shared_Posts",
        ascending=False
    )

    st.metric(
        "Matched Posts in Selected LDA Topic",
        f"{int(total_shared):,}"
    )

    # Top five overlapping BERTopic themes
    fig_top_overlap = px.bar(
        overlap_detail.head(5),
        x="Shared_Posts",
        y="BERTopic_Label",
        orientation="h",
        text="Shared_Posts",
        color_discrete_sequence=["#0D9488"],
        hover_data={
            "BERTopic_ID": True,
            "Percentage": ":.2f"
        }
    )

    fig_top_overlap.update_traces(
        textposition="outside"
    )

    fig_top_overlap.update_layout(
        height=350,
        xaxis_title="Number of Shared Posts",
        yaxis_title=None,
        margin=dict(l=10, r=40, t=20, b=20)
    )

    fig_top_overlap.update_yaxes(
        categoryorder="total ascending"
    )

    st.plotly_chart(
        fig_top_overlap,
        width="stretch",
        config=CHART_CONFIG
    )

    with st.expander("View Full Topic Overlap Table"):

        st.dataframe(
            overlap_detail,
            hide_index=True,
            width="stretch",
            column_config={
                "BERTopic_ID": "BERTopic ID",
                "BERTopic_Label": "BERTopic Theme",
                "Shared_Posts": "Shared Posts",
                "Percentage": st.column_config.NumberColumn(
                    "Percentage (%)",
                    format="%.2f"
                )
            }
        )

    st.info(
        "Topic overlap reflects shared document assignments "
        "between the two models. It does not directly measure "
        "topic correctness or classification accuracy."
    )


    # Section 4: LDA Hyperparameter Tuning
    st.divider()

    st.subheader("LDA Hyperparameter Tuning")

    st.caption(
        "Explore the experimental configurations used "
        "to optimise the LDA topic modelling approach."
    )

    # Identify selected tuned LDA configuration
    selected_config = tuning_grid.loc[
        (tuning_grid["K"] == int(lda_result["Num_Topics"]))
        & (
            (
                tuning_grid["NPMI_coherence"]
                - lda_result["NPMI_Coherence"]
            ).abs() < 0.00005
        )
        & (
            (
                tuning_grid["topic_diversity"]
                - lda_result["Topic_Diversity"]
            ).abs() < 0.00005
        )
    ]

    # Summary metrics
    tune_col1, tune_col2, tune_col3 = st.columns(3)

    tune_col1.metric(
        "Total Configurations",
        len(tuning_grid)
    )

    tune_col2.metric(
        "Selected K",
        int(lda_result["Num_Topics"])
    )

    tune_col3.metric(
        "Tuned NPMI Coherence",
        f"{lda_result['NPMI_Coherence']:.4f}"
    )

    # Explain hyperparameters
    with st.expander("Understanding LDA Hyperparameters"):

        st.markdown(
            """
            **K — Number of Topics**

            Determines the number of topics generated
            by the LDA model.

            **Alpha — Document-Topic Prior**

            Controls how topics are distributed
            within each document.

            **Beta — Topic-Word Prior**

            Controls how words are distributed
            within each topic.

            **NPMI Coherence**

            Measures the association between words
            within a topic.

            **Topic Diversity**

            Measures the uniqueness of keywords
            across the generated topics.
            """
        )

    # Interactive configuration filters
    st.markdown("#### Explore Tuning Configurations")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        k_options = ["All"] + sorted(
            tuning_grid["K"].unique().tolist()
        )

        selected_k = st.selectbox(
            "Number of Topics (K)",
            options=k_options,
            key="lda_tuning_k"
        )

    with filter_col2:

        tuning_metrics = {
            "NPMI Coherence": "NPMI_coherence",
            "Topic Diversity": "topic_diversity",
            "Runtime (Seconds)": "runtime_seconds"
        }

        selected_metric = st.selectbox(
            "Evaluation Metric",
            options=list(tuning_metrics.keys()),
            key="lda_tuning_metric"
        )

    metric_column = tuning_metrics[selected_metric]

    # Filter configurations
    filtered_tuning = tuning_grid.copy()

    if selected_k != "All":

        filtered_tuning = filtered_tuning.loc[
            filtered_tuning["K"] == selected_k
        ].copy()

    # Generate configuration labels
    filtered_tuning["Configuration"] = (
        "K=" + filtered_tuning["K"].astype(str)
        + " | Alpha="
        + filtered_tuning["alpha"].astype(str)
        + " | Beta="
        + filtered_tuning["beta"].astype(str)
    )

    # Highlight the selected configuration
    filtered_tuning["Status"] = (
        filtered_tuning.index.isin(
            selected_config.index
        )
    )

    filtered_tuning["Status"] = (
        filtered_tuning["Status"].map({
            True: "Selected Model",
            False: "Other Configurations"
        })
    )

    # Sort according to selected metric
    filtered_tuning = filtered_tuning.sort_values(
        metric_column,
        ascending=(selected_metric == "Runtime (Seconds)")
    )

    st.caption(
        f"Showing {len(filtered_tuning)} "
        "experimental configurations."
    )

    # Interactive tuning chart
    fig_tuning = px.bar(
        filtered_tuning,
        x=metric_column,
        y="Configuration",
        orientation="h",
        color="Status",
        color_discrete_map={
            "Selected Model": "#0D9488",
            "Other Configurations": "#E6A23C"
        },
        hover_data={
            "K": True,
            "alpha": True,
            "beta": True,
            "NPMI_coherence": ":.4f",
            "topic_diversity": ":.4f",
            "runtime_seconds": ":.2f"
        },
        text=metric_column
    )

    if selected_metric == "Runtime (Seconds)":

        fig_tuning.update_traces(
            texttemplate="%{x:.2f}",
            textposition="outside",
            cliponaxis=False
        )

    else:

        fig_tuning.update_traces(
            texttemplate="%{x:.4f}",
            textposition="outside",
            cliponaxis=False
        )

    fig_tuning.update_layout(
        height=max(400, len(filtered_tuning) * 38 + 130),
        xaxis_title=selected_metric,
        yaxis_title=None,
        legend_title=None,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        margin=dict(l=10, r=70, t=60, b=20)
    )

    fig_tuning.update_xaxes(
        range=[
            0,
            filtered_tuning[metric_column].max() * 1.18
        ]
    )

    fig_tuning.update_yaxes(
        categoryorder="array",
        categoryarray=filtered_tuning[
            "Configuration"
        ].tolist()[::-1]
    )

    st.plotly_chart(
        fig_tuning,
        width="stretch",
        config=CHART_CONFIG
    )

    st.caption(
        "Teal highlights configurations matching "
        "the selected tuned LDA model results."
    )

    # Selected model information
    st.markdown("#### Selected LDA Model")

    if len(selected_config) == 1:

        best_config = selected_config.iloc[0]

        param1, param2, param3 = st.columns(3)

        param1.metric(
            "Number of Topics (K)",
            int(best_config["K"])
        )

        param2.metric(
            "Alpha",
            str(best_config["alpha"])
        )

        param3.metric(
            "Beta",
            str(best_config["beta"])
        )

        score1, score2, score3 = st.columns(3)

        score1.metric(
            "NPMI Coherence",
            f"{best_config['NPMI_coherence']:.4f}"
        )

        score2.metric(
            "Topic Diversity",
            f"{best_config['topic_diversity']:.4f}"
        )

        score3.metric(
            "Runtime",
            f"{best_config['runtime_seconds']:.2f} s"
        )

    elif len(selected_config) > 1:

        st.warning(
            "Multiple configurations match the tuned "
            "model scores. Verify the selected "
            "hyperparameters in the tuning notebook."
        )

        st.dataframe(
            selected_config,
            hide_index=True,
            width="stretch"
        )

    else:

        st.warning(
            "The selected configuration could not be "
            "matched automatically. Please verify "
            "the original tuning results."
        )

    # Complete tuning results
    with st.expander("View All LDA Tuning Results"):

        st.dataframe(
            tuning_grid.sort_values(
                "NPMI_coherence",
                ascending=False
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "K": "Number of Topics",
                "alpha": "Alpha",
                "beta": "Beta",
                "NPMI_coherence":
                    st.column_config.NumberColumn(
                        "NPMI Coherence",
                        format="%.4f"
                    ),
                "topic_diversity":
                    st.column_config.NumberColumn(
                        "Topic Diversity",
                        format="%.4f"
                    ),
                "runtime_seconds":
                    st.column_config.NumberColumn(
                        "Runtime (Seconds)",
                        format="%.2f"
                    )
            }
        )

    # Tuning improvement
    st.markdown("#### Effect of LDA Tuning")

    improve1, improve2, improve3 = st.columns(3)

    improve1.metric(
        "Tuned C_v Coherence",
        f"{lda_result['Cv_Coherence']:.4f}",
        delta=f"{change('Cv_Coherence'):.2f}%"
    )

    improve2.metric(
        "Tuned NPMI Coherence",
        f"{lda_result['NPMI_Coherence']:.4f}",
        delta=f"{change('NPMI_Coherence'):.2f}%"
    )

    improve3.metric(
        "Tuned Topic Diversity",
        f"{lda_result['Topic_Diversity']:.4f}",
        delta=f"{change('Topic_Diversity'):.2f}%"
    )

    st.caption(
        "Percentage changes are calculated "
        "relative to the baseline LDA model."
    )

    st.info(
        "Hyperparameter tuning (K=25, alpha=0.5, beta=0.01) improves NPMI "
        "coherence and topic diversity compared with the baseline LDA model, "
        "while C_v coherence stays about the same (slightly lower)."
    )

# ---------- Post Fact-Check ----------
with tab8:
    st.header("Post Fact-Check")

    st.caption(
        "Explore how sampled dementia caregiver issues "
        "are addressed by verified reference sources."
    )

    fact_coverage_path = Path("data/topic_coverage_scores.csv")

    if fact_coverage_path.exists():

        fact_coverage = pd.read_csv(fact_coverage_path)

        fact_coverage = fact_coverage.sort_values(
            "Total_Posts", ascending=False
        )

        fact_labels = dict(zip(
            fact_coverage["Topic"],
            fact_coverage["Caregiver_Theme"]
        ))

        fact_choice = st.selectbox(
            "Choose a caregiver theme",
            fact_coverage["Topic"],
            format_func=lambda t: fact_labels[t],
            key="fact_check_theme"
        )

        fact_row = fact_coverage[
            fact_coverage["Topic"] == fact_choice
        ].iloc[0]

        fact_pct = float(fact_row["Coverage_Pct"])
        fact_gap = 100 - fact_pct

        fact_covered = int(fact_row["Covered"])
        fact_partly = int(fact_row["Partly_Covered"])
        fact_not_covered = int(fact_row["Not_Covered"])
        fact_not_applicable = int(fact_row["Not_Applicable"])

        fact_evaluated = (
            fact_covered + fact_partly + fact_not_covered
        )

        fact_total_sampled = (
            fact_evaluated + fact_not_applicable
        )

        st.subheader(fact_labels[fact_choice])

        fc1, fc2, fc3, fc4 = st.columns(4)

        fc1.metric(
            "Total Sampled Posts",
            fact_total_sampled
        )

        fc2.metric(
            "Evaluated Posts",
            fact_evaluated
        )

        fc3.metric(
            "Topic Coverage",
            f"{fact_pct:.2f}%" if fact_evaluated > 0 else "N/A"
        )

        fc4.metric(
            "Coverage Gap",
            f"{fact_gap:.2f}%" if fact_evaluated > 0 else "N/A"
        )

        if fact_evaluated > 0:
            st.progress(fact_pct / 100)

        st.markdown("**Validation Breakdown**")

        fc5, fc6, fc7, fc8 = st.columns(4)

        fc5.metric("Covered", fact_covered)

        fc6.metric("Partly Covered", fact_partly)

        fc7.metric("Not Covered", fact_not_covered)

        fc8.metric("Not Applicable", fact_not_applicable)

        st.info(
            f"Out of {fact_total_sampled} sampled posts, "
            f"{fact_evaluated} were evaluated and "
            f"{fact_not_applicable} were excluded as Not Applicable. "
            "The coverage score measures how well caregiver "
            "issues are addressed by the reference knowledge "
            "base, rather than factual accuracy."
        )

        # How far the Validation Agent's labels can be trusted (validation_benchmark notebook)
        benchmark_path = Path("data/validation_benchmark/evaluation_metrics.csv")  # 05 metrics live in data/evaluation_metrics.csv

        if benchmark_path.exists():

            st.divider()
            st.subheader("How reliable is the Validation Agent?")

            bench_metrics = (
                pd.read_csv(benchmark_path)
                .set_index("Metric")["Value"]
            )

            b1, b2, b3 = st.columns(3)

            b1.metric(
                "Agreement with manual check",
                f"{bench_metrics['Accuracy']:.0%}"
            )

            b2.metric(
                "Cohen's kappa",
                f"{bench_metrics['Cohen_Kappa']:.2f}"
            )

            b3.metric(
                "Addressed vs not addressed",
                f"{bench_metrics['Binary_Accuracy']:.0%}"
            )

            st.caption(
                f"{int(bench_metrics['Items_Checked'])} posts (stratified across all four labels) "
                "were labelled by hand without seeing the agent's labels, then compared with the agent. "
                "Kappa corrects agreement for chance: above 0.60 is substantial, above 0.80 almost perfect. "
                "With 20 posts, these numbers are rough estimates."
            )

        st.divider()

        st.subheader("Individual Post Validation")

        st.caption(
            "Explore validation statuses, supporting sources, "
            "evidence passages and explanations for "
            "privacy-reviewed sample posts."
        )

        validation_path = Path("data/post_validations.csv")

        if validation_path.exists():

            validation_data = pd.read_csv(validation_path)

            selected_validations = validation_data[
                validation_data["topic_id"] == fact_choice
            ]

            if selected_validations.empty:

                st.info(
                    "Individual validation results for this "
                    "theme are not available yet."
                )

            else:

                st.caption(
                    f"{len(selected_validations)} de-identified "
                    "sample posts available. These examples "
                    "illustrate individual validation results "
                    "and are not representative of the overall "
                    "topic coverage distribution."
                )

                for i, (_, item) in enumerate(
                    selected_validations.iterrows(), start=1
                ):

                    with st.container(border=True):

                        st.markdown(f"### Sample Post {i}")

                        status = item["coverage_status"]

                        if status == "Covered":
                            st.success("Covered")

                        elif status == "Partly Covered":
                            st.warning("Partly Covered")

                        elif status == "Not Covered":
                            st.error("Not Covered")

                        elif str(status).strip().lower() == "not applicable":
                            st.info("Not Applicable")

                        else:
                            st.warning("Unknown validation status")

                        st.markdown("**Caregiver Issue**")

                        st.write(
                            item["caregiver_issue_or_claim"]
                        )

                        st.metric(
                            "Validation Score",
                            f"{item['score']:.1f} / 1.0"
                        )

                        st.markdown("**Explanation**")

                        st.write(item["explanation"])

                        st.markdown("**Reference Source**")

                        st.write(item["matched_source"])

                        with st.expander(
                            "View Supporting Evidence"
                        ):

                            st.write(
                                item["matched_passage"]
                            )

                st.caption(
                    "Only privacy-reviewed validation results "
                    "are displayed. Original Reddit post excerpts "
                    "are not shown."
                )

        else:

            st.info(
                "Individual validation results will be "
                "displayed after privacy review."
            )

    else:
        st.warning("Topic coverage data is not available.")
# ---------- Footer ----------
st.divider()
st.caption("CSC649 group project · Data: public r/dementia posts from the Arctic Shift archive, "
           "de-identified · Model: BERTopic (all-MiniLM-L6-v2, UMAP, HDBSCAN) · "
           "For awareness only, not medical advice.")