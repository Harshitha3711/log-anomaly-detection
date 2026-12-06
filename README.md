# Log Anomaly Detection (HDFS)

Finds abnormal blocks in HDFS server logs, ranks them by severity and shows possible clues.

## Method
1. Parse log lines into templates with Drain3.
2. Count each template per block.
3. Train and compare Isolation Forest, Logistic Regression and Random Forest.
4. Show results in a Streamlit dashboard.

## Data
LogHub HDFS_v1. A stratified sample of 20,000 blocks was used, split 70/30 into train and test.

## Test results (6,000 blocks, 176 anomalies)
| Model | Precision | Recall | F1 |
|---|---|---|---|
| Isolation Forest | 0.848 | 0.665 | 0.745 |
| Logistic Regression | 0.977 | 0.983 | 0.980 |
| Random Forest | 1.000 | 0.977 | 0.989 |

## Features
Severity ranking, block clues, threshold slider, log viewer and search, insights charts,
incident report and CSV downloads, rule-based troubleshooting assistant, model comparison.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
- Tested on HDFS logs only; results may not carry over to other systems.
- Templates were learned from the whole sample before the train/test split.
- Isolation Forest's contamination value uses the training anomaly rate.
- Clues and suggested checks are not proven root causes.
- The assistant matches keywords; it is not a language model.
