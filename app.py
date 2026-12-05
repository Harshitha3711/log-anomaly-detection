import re

import joblib
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Log Anomaly Detection", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


m = load_model()
BLOCK = re.compile(r"blk_-?\d+")


@st.cache_data
def parse(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        blocks = set(BLOCK.findall(line))
        if not blocks:
            continue
        c = m["miner"].match(line.split(maxsplit=5)[-1], full_search_strategy="fallback")
        event = str(c.cluster_id) if c else "new"
        rows += [(b, event, line) for b in blocks]
    return pd.DataFrame(rows, columns=["BlockId", "EventId", "Line"])


def explain(row, n=5):
    z = (row - m["mean"]) / (m["std"] + 0.1)
    z = z[z.abs() > 1]
    out = []
    for event in z.abs().sort_values(ascending=False).head(n).index:
        direction = "MORE" if row[event] > m["mean"][event] else "LESS"
        out.append(f"{direction} than normal: {m['templates'][int(event)]} "
                   f"(seen {int(row[event])}, normal average {m['mean'][event]:.2f})")
    return out or ["No single template count stands out."]


st.markdown("""
<style>
.stApp {background: #0b1120; color: #e2e8f0;}
[data-testid="stSidebar"] {background: #111a2e;}
[data-testid="stHeader"] {background: transparent;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
[data-testid="stMetricValue"] {color: #e2e8f0;}
.hero {padding: 28px 32px; border-radius: 18px; margin-bottom: 18px;
       background: linear-gradient(120deg, #4f46e5, #0891b2);}
.hero h1 {margin: 0; padding: 0; color: white;}
[data-testid="stMetric"] {background: #17223b; border: 1px solid #2b3a5c;
       border-radius: 14px; padding: 16px;}
.stButton button, .stDownloadButton button {background: #4f46e5; color: white; border: 0;}
.stButton button p, .stDownloadButton button p {color: white;}
[data-testid="stFileUploaderDropzone"] {background: #17223b;}
</style>
<div class="hero"><h1>🛰️ LogSentinel</h1>
<p>Spot abnormal HDFS blocks, rank them by severity and see the clues.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Controls")
    upload = st.file_uploader("Upload an HDFS log file", type=["log", "txt"])
    if st.button("▶ Try with sample log"):
        st.session_state["sample"] = True
    threshold = st.slider("Alert threshold (lower = more alerts)", 0.05, 0.95, 0.50, 0.05)
    st.divider()
    st.markdown("**How it works**")
    st.markdown("1. Parse lines with Drain3\n2. Count patterns per block\n"
                "3. Score with Random Forest\n4. Show unusual counts")

tab_detect, tab_insight, tab_compare = st.tabs(
    ["🚨 Detect", "📊 Insights", "🏆 Model comparison"])

with tab_detect:
    text = None
    if upload:
        text = upload.getvalue().decode("utf-8", errors="ignore")
    elif st.session_state.get("sample"):
        try:
            with open("sample.log", encoding="utf-8") as f:
                text = f.read()
            st.info("Showing the demo sample, which deliberately contains many anomalies.")
        except FileNotFoundError:
            st.error("sample.log is missing from the repository.")

    if text is None:
        st.info("👈 Upload a log file or click **Try with sample log** in the sidebar.")

    if text is not None:
        logs = parse(text)
        if logs.empty:
            st.error("No HDFS block IDs found in this file.")
        else:
            X = pd.crosstab(logs["BlockId"], logs["EventId"]).reindex(
                columns=m["columns"], fill_value=0)
            scores = pd.Series(m["model"].predict_proba(X)[:, 1], index=X.index)
            flagged = scores[scores >= threshold].sort_values(ascending=False)

            a, b, c = st.columns(3)
            a.metric("Blocks", len(X))
            b.metric("Flagged", len(flagged))
            c.metric("Lines with new patterns", int((logs["EventId"] == "new").sum()))

            new = logs[logs["EventId"] == "new"]
            if not new.empty:
                st.warning("Some lines match no known template. The model does not score them.")
                st.dataframe(new[["BlockId", "Line"]])

            if flagged.empty:
                st.success("No blocks crossed the threshold.")
            else:
                st.subheader("Flagged blocks, most severe first")
                table = flagged.rename("Severity").reset_index()
                st.dataframe(
                    table, hide_index=True,
                    column_config={"Severity": st.column_config.ProgressColumn(
                        "Severity", min_value=0.0, max_value=1.0, format="%.2f")})

                left, right = st.columns(2)
                with left:
                    st.markdown("**Flagged vs not flagged**")
                    pie = pd.DataFrame({"Status": ["Flagged", "Not flagged"],
                                        "Blocks": [len(flagged), len(X) - len(flagged)]})
                    st.altair_chart(alt.Chart(pie).mark_arc(innerRadius=70).encode(
                        theta="Blocks:Q",
                        color=alt.Color("Status:N", scale=alt.Scale(
                            domain=["Flagged", "Not flagged"],
                            range=["#f43f5e", "#22c55e"])),
                        tooltip=["Status", "Blocks"]), use_container_width=True)
                with right:
                    st.markdown("**Most common messages in flagged blocks**")
                    common = logs[logs["BlockId"].isin(flagged.index)
                                  & (logs["EventId"] != "new")]["EventId"].value_counts().head(8)
                    st.dataframe(pd.DataFrame({
                        "Message pattern": [m["templates"][int(e)] for e in common.index],
                        "Lines": common.values}), hide_index=True)

                block = st.selectbox("Inspect a block", flagged.index)
                st.markdown("**Possible clues**")
                for reason in explain(X.loc[block]):
                    st.text(reason)

                lines = logs[logs["BlockId"] == block]["Line"]
                query = st.text_input("Search in this block's lines")
                if query:
                    lines = lines[lines.str.contains(query, case=False, regex=False)]
                st.code("\n".join(lines))

                report = ["INCIDENT REPORT", f"Threshold: {threshold:.2f}",
                          f"Blocks checked: {len(X)}, flagged: {len(flagged)}", ""]
                for blk, score in flagged.items():
                    report.append(f"{blk}  severity {score:.2f}")
                    report += [f"  - {r}" for r in explain(X.loc[blk], 3)]
                st.download_button("Download incident report", "\n".join(report),
                                   "incident_report.txt")

with tab_insight:
    if text is None or logs.empty:
        st.info("Load a log file to see insights.")
    else:
        level = pd.cut(scores, [-0.01, 0.3, 0.7, 1.0], labels=["Low", "Medium", "High"])
        health = 100 * (1 - len(flagged) / len(X))
        a, b, c, d = st.columns(4)
        a.metric("Blocks not flagged", f"{health:.0f}%")
        b.metric("High risk", int((level == "High").sum()))
        c.metric("Medium risk", int((level == "Medium").sum()))
        d.metric("Low risk", int((level == "Low").sum()))
        st.progress(health / 100)

        parts = logs["Line"].str.split(n=5, expand=True).reindex(columns=range(6))
        info = pd.DataFrame({
            "Level": parts[3], "Component": parts[4].str.rstrip(":"),
            "Status": logs["BlockId"].isin(flagged.index).map(
                {True: "Flagged", False: "Not flagged"})})
        colors = alt.Scale(domain=["Flagged", "Not flagged"], range=["#f43f5e", "#22c55e"])

        left, right = st.columns(2)
        with left:
            st.subheader("Severity distribution")
            st.altair_chart(alt.Chart(pd.DataFrame({"Severity": scores.values})).mark_bar(
                color="#6366f1").encode(
                x=alt.X("Severity:Q", bin=alt.Bin(extent=[0, 1], step=0.1)),
                y=alt.Y("count()", title="Blocks")), use_container_width=True)
        with right:
            st.subheader("Log levels")
            st.altair_chart(alt.Chart(info).mark_bar().encode(
                x=alt.X("Level:N"), y=alt.Y("count()", title="Lines"),
                color=alt.Color("Status:N", scale=colors)), use_container_width=True)

        st.subheader("Which components are involved?")
        st.altair_chart(alt.Chart(info).mark_bar().encode(
            y=alt.Y("Component:N", sort="-x", title=None,
                    axis=alt.Axis(labelLimit=300)),
            x=alt.X("count()", title="Lines"),
            color=alt.Color("Status:N", scale=colors)), use_container_width=True)

        st.subheader("Look up any block")
        wanted = st.selectbox("Type or pick a block ID", X.index)
        st.metric("Severity", f"{scores[wanted]:.2f}", help="Random Forest anomaly score")
        st.code("\n".join(logs[logs["BlockId"] == wanted]["Line"]))

        result = pd.DataFrame({"BlockId": X.index, "Severity": scores.values,
                               "Risk": level.astype(str).values})
        st.download_button("Download all results (CSV)", result.to_csv(index=False),
                           "block_scores.csv", "text/csv")

with tab_compare:
    try:
        results = pd.read_csv("results.csv")
        tests = pd.read_csv("test_scores.csv")
    except FileNotFoundError:
        st.info("Add results.csv and test_scores.csv to see the comparison.")
    else:
        st.subheader("Test set results")
        st.dataframe(results)
        st.bar_chart(results.set_index("Model")[["Precision", "Recall", "F1"]], stack=False)

        st.subheader(f"Random Forest on the test set at threshold {threshold:.2f}")
        pred = tests["score"] >= threshold
        real = tests["label"] == 1
        tp, fp = int((pred & real).sum()), int((pred & ~real).sum())
        fn, tn = int((~pred & real).sum()), int((~pred & ~real).sum())
        a, b = st.columns(2)
        a.metric("Precision", f"{tp / max(tp + fp, 1):.3f}")
        b.metric("Recall", f"{tp / max(tp + fn, 1):.3f}")
        st.table(pd.DataFrame([[tn, fp], [fn, tp]],
                              index=["Actual normal", "Actual anomaly"],
                              columns=["Predicted normal", "Predicted anomaly"]))
        
