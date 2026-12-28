"""AirlineIQ • Streamlit presentation layer for the local inference service."""

from html import escape
from pathlib import Path
import io
import json
import re

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports/final_evaluation"
PLAN = json.loads((REPORT / "selection.json").read_text())
API = "http://127.0.0.1:8120"
DEMO = "The cabin crew were wonderful. I loved the food and the entertainment. My seat was uncomfortable. Our flight was delayed by two hours."
COLORS = {"positive": "#007768", "neutral": "#486699", "negative": "#b64730"}
MODES = {"primary": "Transformers", "cpu_fallback": "Classic ML · CPU"}

st.set_page_config(page_title="AirlineIQ", page_icon="✈️", layout="wide")
st.html(
    """<style>
.stMainBlockContainer {max-width:1160px;padding-top:4rem}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-radius:16px}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.45rem}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.65rem;border-radius:9px;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#20475b}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#204257}
.eyebrow {font-size:12px;letter-spacing:1.8px;font-weight:750;color:#007669}
.tag {display:inline-block;font-weight:650;padding:4px 12px;border-radius:30px;font-size:14px}
.line {display:grid;grid-template-columns:110px auto 68px;gap:12px;align-items:center;padding:14px 0;border-top:1px solid #e1e8ed;overflow-wrap:anywhere}
@media(max-width:600px){.line {grid-template-columns:95px auto}.line small{display:none}}
</style>"""
)


def call(path, **body):
    try:
        r = requests.post(API + "/" + path, json=body, timeout=240)
        if r.status_code in (422, 503):
            st.warning(r.json()["detail"])
            st.stop()
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        st.error("Inference failed. Check the FastAPI terminal and try again.")
        st.stop()


def tag(label):
    c = COLORS[label]
    return (
        f'<span class="tag" style="color:{c};background:{c}14">{label.title()}</span>'
    )


def score(p):
    value = p["scores"][p["label"]]
    return f"{value:.1%}" if p["kind"] == "probability" else f"{value:+.3f}"


def note(p):
    return (
        " · truncated" if p["truncated"] else " · no known terms" if p["empty"] else ""
    )


def controls(prefix):
    a, b = st.columns(2)
    task = a.selectbox(
        "Input type", list(PLAN), format_func=str.title, key=prefix + "task"
    )
    mode = b.selectbox(
        "Model", list(MODES), format_func=PLAN[task].get, key=prefix + "mode"
    )
    return task, mode


def live():
    st.title("Live sentiment analyzer")
    st.write(
        "Explore the overall impression of a flight and the sentiment of each sentence."
    )
    left, right = st.columns([1.35, 1])
    with left.container(border=True):
        text = st.text_area("Passenger review", DEMO, height=144, max_chars=30000)
        mode = st.selectbox("Model family", list(MODES), format_func=MODES.get)
        run = st.button(
            "Analyze review",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        )
    key = (text.strip(), mode)
    if run or ("live" not in st.session_state and text == DEMO):
        if not key[0]:
            st.warning("Enter a review first.")
            return
        with st.spinner("Reading the review…"):
            st.session_state.live = key, call("predict", text=text, mode=mode)
    if st.session_state.get("live", (None,))[0] != key:
        right.info("Select Analyze review to update your results.")
        return
    result = st.session_state.live[1]
    p = result["review"]
    with right.container(border=True):
        st.caption("OVERALL SENTIMENT   /   " + p["model"])
        st.html(
            f'<div style="color:{COLORS[p["label"]]};font-size:34px;font-weight:700">{p["label"].title()} · {score(p)}</div>'
        )
        for name in COLORS:
            value = p["scores"][name]
            st.html(
                f'<div>{name.title()}<b style="float:right">{value:.1%}</b></div>'
                f'<div style="margin-top:6px;background:#ebf0f4;border-radius:6px">'
                f'<div style="background:{COLORS[name]};height:9px;width:{100*value}%;border-radius:6px"></div></div>'
            )
        st.caption("Model probabilities are uncalibrated." + note(p))
    with st.container(border=True):
        rows = result["sentences"]
        st.subheader(f"Sentence breakdown · {len(rows)}")
        st.caption(
            PLAN["sentences"][mode]
            + (
                "  /  SVM decision margins"
                if mode != "primary"
                else "  /  Predicted class probabilities"
            )
        )
        st.html(
            "".join(
                f'<div class="line"><div>{tag(x["label"])}</div><div>{escape(x["text"])}{note(x)}</div><small>{score(x)}</small></div>'
                for x in rows
            )
        )


def csv_bytes(frame):
    def protect(value):
        if isinstance(value, str) and re.match(r"^\s*[=+@-]", value):
            return "'" + value
        return value

    return (
        frame.map(protect)
        .to_csv(index=False, header=[protect(c) for c in frame.columns])
        .encode("utf-8-sig")
    )


def classify(frame, column, task, mode):
    texts = frame[column].astype(str).str.strip().tolist()
    valid = [i for i, t in enumerate(texts) if 0 < len(t) <= 30000]
    rows = [{"status": "blank" if not t else "too long"} for t in texts]
    bar = st.progress(0)
    for start in range(0, len(valid), 64):
        ids = valid[start : start + 64]
        result = call("batch", texts=[texts[i] for i in ids], task=task, mode=mode)
        for i, p in zip(ids, result["predictions"], strict=True):
            rows[i] = dict(
                status=note(p).removeprefix(" · ") or "ok",
                model=p["model"],
                sentiment=p["label"],
                kind=p["kind"],
                **p["scores"],
            )
        bar.progress((start + len(ids)) / len(valid))
    bar.empty()
    prefix = "iq_"
    while any(c.startswith(prefix) for c in frame.columns):
        prefix = "_" + prefix
    return frame.join(pd.DataFrame(rows).add_prefix(prefix)), prefix


def batch():
    st.title("Batch CSV prediction")
    st.write(
        "Score one review or one sentence per row. Use a UTF-8 CSV with headers and up to 5,000 rows."
    )
    sample = pd.DataFrame(
        {
            "id": ["001", "002", "003"],
            "text": ["The flight was smooth.", "", "Our bags were lost."],
        }
    )
    st.download_button("Download sample CSV", csv_bytes(sample), "sample.csv")
    file = st.file_uploader("Upload CSV", type="csv")
    if file is None:
        if not st.checkbox("Try the sample data"):
            return
        frame = sample
    else:
        try:
            frame = pd.read_csv(
                io.BytesIO(file.getvalue()),
                dtype=str,
                keep_default_na=False,
                encoding="utf-8-sig",
                nrows=5001,
                skip_blank_lines=False,
                engine="python",
            )
        except (ValueError, UnicodeError):
            st.error("Check the CSV encoding, headers and quoting.")
            return
    if not 1 <= len(frame) <= 5000:
        st.warning("Provide between 1 and 5,000 rows.")
        return
    cols = list(frame.columns)
    column = st.selectbox(
        "Text column", cols, index=cols.index("text") if "text" in cols else 0
    )
    task, mode = controls("batch")
    st.dataframe(frame.head(), hide_index=True)
    key = (file.file_id if file else "sample", column, task, mode)
    if st.button("Run predictions", type="primary"):
        st.session_state.batch_result = key, classify(frame, column, task, mode)
    if st.session_state.get("batch_result", (None,))[0] == key:
        out, prefix = st.session_state.batch_result[1]
        st.success(
            " · ".join(
                f"{n:,} {label}"
                for label, n in out[prefix + "status"].value_counts().items()
            )
        )
        st.dataframe(out, hide_index=True)
        st.caption(
            "Blank rows and inputs over 30,000 characters are skipped. SVM scores are margins. Formula-like text gets a leading apostrophe in exports."
        )
        st.download_button(
            "Download predictions",
            csv_bytes(out),
            "airline_predictions.csv",
            "text/csv",
        )


@st.cache_data
def history():
    df = pd.read_csv(
        ROOT / "data/processed/airlines_clean.csv",
        usecols=[
            "review_id",
            "airline",
            "review_date",
            "overall_rating",
            "recommended",
        ],
    )
    df["year"] = pd.to_datetime(df.review_date).dt.year
    return df, pd.read_csv(ROOT / "data/processed/aspects/review_aspects.csv")


def dashboard():
    st.title("Airline comparison")
    st.write(
        "Compare historical passenger ratings and recommendations across airlines."
    )
    data, aspects = history()
    names = sorted(data.airline.unique())
    airlines = st.multiselect("Airlines · leave empty for all", names)
    lo, hi = int(data.year.min()), int(data.year.max())
    first, last = st.slider("Review years", lo, hi, (lo, hi))
    df = data[data.airline.isin(airlines or names) & data.year.between(first, last)]
    if df.empty:
        st.info("No reviews match these filters.")
        return
    a, b, c = st.columns(3)
    a.metric("Reviews", f"{len(df):,}")
    b.metric("Mean rating", f"{df.overall_rating.mean():.2f} / 10")
    c.metric("Recommended", f"{df.recommended.mean():.1%}")
    summary = (
        df.groupby("airline", as_index=False)
        .agg(
            reviews=("review_id", "size"),
            rating=("overall_rating", "mean"),
            recommended=("recommended", "mean"),
        )
        .sort_values("recommended")
    )
    compare, trend, services = st.tabs(
        ["Recommendation rate", "Rating trend", "Service sentiment"]
    )
    with compare:
        fig = px.bar(
            summary,
            x="recommended",
            y="airline",
            orientation="h",
            text_auto=".1%",
            hover_data=["reviews"],
            color_discrete_sequence=["#007669"],
        )
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title=None)
        fig.update_yaxes(title=None)
        st.plotly_chart(fig)
        st.dataframe(summary.round(3), hide_index=True)
        st.download_button(
            "Download comparison", csv_bytes(summary), "airline_comparison.csv"
        )
    with trend:
        timeline = df.groupby(["year", "airline"], as_index=False).agg(
            rating=("overall_rating", "mean"), reviews=("review_id", "size")
        )
        st.plotly_chart(
            px.line(
                timeline,
                x="year",
                y="rating",
                color="airline",
                markers=True,
                hover_data=["reviews"],
                range_y=[1, 10],
            )
        )
    with services:
        aspect = st.selectbox("Service", sorted(aspects.aspect.unique()))
        sub = aspects[aspects.review_id.isin(df.review_id) & (aspects.aspect == aspect)]
        st.caption(
            f"{len(sub):,} matching review–service pairs in the Section 9 subset. Mixed means both positive and negative mentions."
        )
        if len(sub):
            counts = (
                sub.groupby(["airline", "sentiment"]).size().reset_index(name="reviews")
            )
            st.plotly_chart(
                px.bar(
                    counts,
                    x="reviews",
                    y="airline",
                    color="sentiment",
                    orientation="h",
                    color_discrete_map={**COLORS, "mixed": "#ab7925"},
                )
            )
    st.caption(
        "Ratings and recommendations come from the cleaned dataset. Service sentiment is model-generated. Sample sizes vary and boundary years may be partial."
    )


def aspects():
    st.title("Aspect-based sentiment")
    st.write(
        "Find the services a passenger mentions and see how they felt about each one."
    )
    text = st.text_area(
        "Passenger review", DEMO, height=130, max_chars=30000, key="aspect_input"
    )
    if st.button("Find services", type="primary"):
        with st.spinner("Matching service phrases and scoring mentions…"):
            st.session_state.mentions = text, call("aspects", text=text)["mentions"]
    st.caption(
        "Section 9 matches known phrases, then classifies each target in context. Implicit references may be missed."
    )
    if st.session_state.get("mentions", (None,))[0] != text:
        return
    rows = st.session_state.mentions[1]
    if not rows:
        st.info(
            "No known service phrases found. Try mentioning the seat, cabin crew or food."
        )
        return
    selected = st.multiselect("Filter services", sorted({x["aspect"] for x in rows}))
    for x in rows:
        if selected and x["aspect"] not in selected:
            continue
        s, i, j = x["sentence"], x["start"], x["end"]
        with st.container(border=True):
            st.html(
                f'<b>{escape(x["aspect"])}</b> &nbsp; {tag(x["sentiment"])} &nbsp; {x["score"]:.1%}'
                f'<div style="margin-top:10px">{escape(s[:i])}<mark>{escape(s[i:j])}</mark>{escape(s[j:])}</div>'
            )


def insights():
    st.title("Model insights")
    explain, metrics = st.tabs(["Explain a prediction", "Model performance"])
    with explain:
        task, mode = controls("explain")
        text = st.text_area(
            "Excerpt · up to 60 words",
            "The staff were friendly but the seats were terribly cramped.",
            max_chars=600,
        )
        if st.button("Explain prediction", type="primary"):
            with st.spinner("Computing word contributions…"):
                st.session_state.explanation = (task, mode, text), call(
                    "explain", task=task, mode=mode, text=text
                )
        if st.session_state.get("explanation", (None,))[0] == (task, mode, text):
            x = st.session_state.explanation[1]
            st.subheader(f'{x["prediction"].title()} · {x["model"]}')
            st.caption(
                f'{x["method"]}  /  Teal supports the predicted class. Orange opposes it. Hover for signed contributions.'
            )
            scale = max(map(abs, x["values"])) or 1
            spans = []
            for word, v in zip(x["words"], x["values"], strict=True):
                rgb = "15,179,153" if v > 0 else "240,104,47"
                spans.append(
                    f'<span title="{v:+.4f}" style="padding:5px;border-radius:5px;background:rgba({rgb},{.5*abs(v)/scale})">{escape(word)}</span>'
                )
            st.html(
                '<div style="line-height:2.5;font-size:19px;overflow-wrap:anywhere">'
                + " ".join(spans)
                + "</div>"
            )
            st.caption(
                f'{x["units"]} · baseline {x["baseline"]:.3f} · final score {x["score"]:.3f} · residual {x["residual"]:.4f}'
            )
            if x.get("truncated") or not x.get("converged", True):
                st.warning(
                    "The input was truncated or attribution did not converge. Try a shorter excerpt."
                )
            with st.expander("Word contributions"):
                st.dataframe(
                    pd.DataFrame({"Word": x["words"], "Contribution": x["values"]}),
                    hide_index=True,
                )
    with metrics:
        df = pd.read_csv(REPORT / "metrics.csv")
        task = st.selectbox("Classification level", list(PLAN), format_func=str.title)
        domain = st.selectbox(
            "Evaluation set", ["Singapore strict", "test", "Singapore", "validation"]
        )
        sub = df[(df.task == task) & (df.domain == domain)].sort_values(
            "macro_f1", ascending=False
        )
        st.write(
            f'Selected for deployment · **{PLAN[task]["primary"]}**  /  CPU · **{PLAN[task]["cpu_fallback"]}**'
        )
        st.caption(
            "Section 11 compares predictions with "
            + (
                "rating-derived review labels."
                if task == "reviews"
                else "VADER sentence labels. Agreement does not measure human accuracy."
            )
        )
        st.plotly_chart(
            px.bar(
                sub,
                x="macro_f1",
                y="model",
                orientation="h",
                range_x=[0, 1],
                text_auto=".3f",
                color_discrete_sequence=["#007669"],
            ).update_yaxes(autorange="reversed")
        )
        st.dataframe(sub.drop(columns=["task", "domain"]).round(4), hide_index=True)
        with st.expander("Local latency benchmark · milliseconds"):
            times = pd.read_csv(REPORT / "latency.csv")
            st.dataframe(times[times.task == task].round(2), hide_index=True)


pages = {
    "Live analyzer": live,
    "Batch prediction": batch,
    "Airline comparison": dashboard,
    "Aspect sentiment": aspects,
    "Model insights": insights,
}
with st.sidebar:
    st.html(
        '<div style="font-size:29px;font-weight:750;letter-spacing:-1px"><span style="color:#51d6bb">✈︎</span> &nbsp;AirlineIQ</div>'
    )
    st.divider()
    page = st.radio("Workspace", list(pages), key="page")
    st.divider()
    st.caption("DEPLOYED MODELS")
    for task, models in PLAN.items():
        st.write(f'{task.title()} · **{models["primary"]}**')
    st.link_button("FastAPI documentation ↗", API + "/docs")
st.html('<div class="eyebrow">AIRLINEIQ &nbsp; / &nbsp; PASSENGER EXPERIENCE</div>')
pages[page]()
