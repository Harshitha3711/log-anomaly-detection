import re

import joblib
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


st.title("🔍 Log Anomaly Detection Dashboard")
st.caption("Finds abnormal HDFS blocks in server logs, ranks them and shows possible clues.")

for col, (head, body) in zip(st.columns(4), [
        ("1. Parse", "Drain3 turns raw lines into templates"),
        ("2. Count", "Templates are counted for each block"),
        ("3. Detect", "Random Forest scores each block"),
        ("4. Explain", "Unusual counts are shown as clues")]):
    with col.container(border=True):
        st.markdown(f"**{head}**")
        st.write(body)
tab_detect, tab_compare = st.tabs(["Detect", "Model comparison"])

with tab_detect:
    upload = st.file_uploader("Upload an HDFS log file", type=["log", "txt"])
    threshold = st.slider("Alert threshold (lower = more alerts)", 0.05, 0.95, 0.50, 0.05)

    if st.button("▶ Try with sample log", type="primary"):
        st.session_state["sample"] = True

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
                    st.bar_chart(pd.DataFrame(
                        {"Blocks": [len(flagged), len(X) - len(flagged)]},
                        index=["Flagged", "Not flagged"]))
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
