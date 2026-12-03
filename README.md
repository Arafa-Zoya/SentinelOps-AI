# SentinelOps AI
### AI-Powered Cybersecurity Incident Investigation & Response Platform

SentinelOps AI is an interactive cybersecurity analytics platform that uses machine learning to identify anomalous security events, investigate potential incidents, calculate risk levels, and demonstrate simulated incident response workflows.

The project is designed as a Security Operations Center (SOC) dashboard, bringing threat monitoring, incident investigation, response tracking, and model evaluation into one interface.

## Key Features

- **Synthetic Security Data:** Generate reproducible security event datasets.
- **Anomaly Detection:** Apply an Isolation Forest machine learning model to identify unusual activity.
- **Risk Scoring:** Calculate incident risk scores and classify severity.
- **Incident Investigation:** Generate investigation summaries and recommended actions.
- **Incident Management:** Review incidents and track response decisions.
- **Simulated Response Engine:** Demonstrate approval, rejection, and resolution workflows.
- **Audit Logging:** Record analyst decisions and simulated response actions.
- **Threat Analytics:** Explore event patterns, severity distributions, and attack trends.
- **Model Evaluation:** Review classification metrics and confusion matrices.
- **Interactive SOC Dashboard:** Explore the system through a multi-page Streamlit interface.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, Isolation Forest |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Testing | Pytest |
| Project Configuration | pyproject.toml |

## Project Structure

```text
SentinelOps-AI/
├── dashboard.py
├── pyproject.toml
├── README.md
├── .gitignore
├── reports/
│   └── confusion_matrix.html
├── src/
│   └── sentinelops/
│       ├── data_generator.py
│       ├── detector.py
│       ├── evaluation.py
│       ├── incident_engine.py
│       └── response_engine.py
└── tests/
    └── test_core.py
