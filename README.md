# Rovika Technologies
## Enterprise AI Customer Intelligence & Operations Platform

An integrated enterprise AI platform combining Data Engineering, Machine Learning, Natural Language Processing, Document Intelligence, Retrieval-Augmented Generation (RAG), and autonomous business operations with human oversight.

## 1. Project Overview

The Enterprise AI Customer Intelligence & Operations Platform demonstrates how disconnected enterprise data and documents can be transformed into actionable insights and AI-assisted business workflows.

The platform integrates:

- Structured business data ingestion, cleaning, enrichment, and analytics.
- Customer churn prediction, revenue estimation, and segmentation.
- Support ticket classification and entity extraction.
- LLM-powered structured document analysis.
- Hybrid knowledge retrieval and cited conversational AI.
- ReAct-based business operations agent with Human-in-the-Loop (HITL) approvals.

**Organization:** Rovika Technologies  
**Project Version:** 1.0

## 2. Key Features

### 2.1 Data Engineering and Analytics

- CSV, Excel, and JSON data processing.
- Data cleaning, duplicate detection, and missing-value handling.
- External REST API-based data enrichment.
- Inner, left, and outer dataset joins.
- Customer and sales aggregations.
- Exploratory Data Analysis (EDA).
- Matplotlib visualizations and exploratory summary reports.
- Notebook and Python script-based analysis.

### 2.2 Machine Learning

- Customer churn prediction.
- Revenue prediction.
- Customer segmentation using K-Means.
- Scikit-learn Pipeline and ColumnTransformer preprocessing.
- Numerical and categorical feature preprocessing.
- Model comparison and cross-validation.
- Model persistence and inference APIs.

Churn experiments include Logistic Regression, Decision Tree, Random Forest, and XGBoost.

Revenue experiments include Linear Regression, Ridge, and Lasso.

### 2.3 Natural Language Processing

- Support ticket classification.
- Ticket sentiment and intent analysis.
- Named Entity Recognition (NER).
- TF-IDF-based text modeling.
- Word2Vec and GloVe experiments.
- DistilBERT-based transformer experiments.
- Custom PyTorch Dataset and DataLoader workflows.
- Model training loops and saved checkpoints.

### 2.4 Document Intelligence

- PDF, DOCX, and TXT document extraction.
- LLM-powered structured document analysis.
- Candidate and document attribute extraction.
- Suitability scoring.
- Strengths, gaps, and reasoning extraction.
- Pydantic-based response validation.
- Prompt-based structured information extraction.

### 2.5 Retrieval-Augmented Generation (RAG)

- Multi-format document ingestion.
- Text chunking and metadata management.
- Sentence Transformer embeddings.
- Qdrant vector database.
- Hybrid vector and BM25 retrieval.
- Reciprocal Rank Fusion (RRF).
- Query rewriting and Hypothetical Document Embeddings (HyDE).
- Cross-encoder reranking.
- Grounded responses with source citations.
- PostgreSQL conversation persistence.
- Streaming chat endpoint.

### 2.6 Autonomous AI Agent

- ReAct-based agent execution.
- Maximum 15-step execution control.
- Nine registered business and knowledge tools.
- JSON-schema tool validation.
- Short-term conversational memory.
- Long-term vector-based memory.
- Tool error handling and recovery.
- Input and output guardrails.
- PII detection and prompt-injection checks.
- Human-in-the-Loop approval for sensitive operations.
- Pending-action management.
- Timestamped audit logging.
- Token, step, and execution-rate limits.

**Registered tools:**

1. `query_sales_db`
2. `search_knowledge_base`
3. `predict_customer_churn`
4. `predict_ticket`
5. `fetch_live_data`
6. `draft_email`
7. `send_email`
8. `update_crm`
9. `generate_report`

Write and send operations use the configured approval workflow.

### 2.7 API and Frontend

- FastAPI backend.
- API-key authentication.
- Request rate limiting.
- Protected API endpoints.
- React and Vite dashboard.
- Knowledge assistant interface.
- Agent execution interface.
- Human approval interface.
- Prediction and knowledge-search views.

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12+ |
| Backend | FastAPI |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| NLP | TF-IDF, Transformers, DistilBERT |
| LLM Integration | Groq and configured LLM APIs |
| Embeddings | Sentence Transformers |
| Vector Database | Qdrant |
| Relational Database | PostgreSQL |
| Retrieval | BM25, RRF, Cross-Encoder |
| Evaluation | RAGAS |
| Validation | Pydantic |
| Frontend | React, Vite |
| Testing | Pytest |
| Environment | venv, pip, Docker |

## 4. Project Structure

```text
rovika_enterprise_ai_platform/
├── artifacts/
├── data/
├── docs/
├── logs/
├── notebooks/
├── outputs/
├── public/
├── reports/
├── scripts/
├── src/
│   ├── App.jsx
│   ├── App.css
│   ├── index.css
│   ├── main.jsx
│   └── rovika/
│       ├── agent/
│       ├── analytics/
│       ├── api/
│       ├── core/
│       ├── database/
│       ├── document_analysis/
│       ├── ingestion/
│       ├── ml/
│       ├── nlp/
│       └── rag/
├── tests/
│   ├── unit/
│   └── integration/
├── .env.example
├── .gitignore
├── package.json
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 5. Installation and Setup

### 5.1 Prerequisites

- Python 3.12 or later.
- Git.
- Docker Desktop.
- Node.js and npm.
- VS Code or another suitable development environment.

### 5.2 Clone Repository

```bash
git clone https://github.com/karthikeyankrishnan93/enterprise-ai-customer-intelligence-platform.git rovika_enterprise_ai_platform
cd rovika_enterprise_ai_platform
```

### 5.3 Create and Activate Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 5.4 Install Backend Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 5.5 Configure Environment Variables

Create a `.env` file using `.env.example` as the reference.

The application configuration includes:

- Application name and environment.
- LLM provider credentials and model configuration.
- API and reviewer authentication settings.
- PostgreSQL connection settings.
- Qdrant connection and collection settings.
- Embedding model and dimension configuration.
- Logging configuration.

Set the required values in your local environment.

**Security:** Never commit `.env` files, API keys, passwords, or access tokens to GitHub.

### 5.6 Start Supporting Services

Start PostgreSQL and Qdrant using the project's configured local Docker setup.

Ensure that the required database, tables, Qdrant collection, and environment configuration are available before starting the backend.

### 5.7 Start Backend

```bash
uvicorn rovika.api.main:app --reload
```

Backend API documentation:

```text
http://127.0.0.1:8000/docs
```

### 5.8 Start Frontend

Run the following commands from the project root:

```bash
npm install
npm run dev
```

Open the Vite development URL displayed in the terminal.

### 5.9 Build and Lint Frontend

```bash
npm run build
npm run lint
```

### 5.10 Run Automated Tests

```bash
pytest -q
```

## 6. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Application health check |
| POST | `/predict/churn` | Customer churn prediction |
| POST | `/predict/revenue` | Revenue prediction |
| POST | `/predict/segmentation` | Customer segmentation |
| POST | `/predict/ticket` | Support ticket prediction |
| POST | `/analyze/document` | Structured document analysis |
| POST | `/search` | Knowledge-base retrieval |
| POST | `/chat` | Grounded RAG conversation |
| POST | `/chat/stream` | Streaming RAG conversation |
| POST | `/agent/run` | AI agent execution |
| POST | `/agent/approve/{action_id}` | Human approval workflow |

Protected endpoints require the configured API authentication header:

```text
x-api-key
```

Reviewer authentication is configured separately for approval operations.

Refer to the FastAPI OpenAPI documentation for request schemas, response formats, and authentication requirements.

## 7. Evaluation and Testing

### 7.1 Automated Test Results

Latest recorded full test execution:

**721 passed, 1 skipped**

Execution time: 73.51 seconds.

This is the result of the recorded test run. Results may change when the codebase is modified.

### 7.2 RAGAS Evaluation

The RAG evaluation used a 25-question golden dataset.

| Evaluation Metric | Average Score |
|---|---:|
| Faithfulness | 0.9200 |
| Answer Relevancy | 0.7800 |
| Context Precision | 0.7891 |
| Context Recall | 0.9800 |

The average faithfulness score exceeds the project acceptance target of 0.85.

Three evaluated questions had faithfulness scores below 0.85. The reported value represents the average across the evaluation dataset.

Evaluation reports are maintained in the project's reports and outputs directories.

### 7.3 Machine Learning Evaluation

The project includes model comparison and evaluation artifacts for churn prediction, revenue prediction, and customer segmentation.

Recorded evaluation observations:

**Churn Prediction**
- Random Forest achieved the highest recorded cross-validation F1 score of 0.5366.
- Logistic Regression achieved a holdout ROC-AUC of 0.7765.
- Model selection and holdout performance are reported separately.

**Revenue Prediction**
- Lasso achieved a cross-validation RMSE of 22,438.62.
- Holdout MAE: 16,769.45.
- Holdout RMSE: 20,915.19.
- Holdout R²: -0.0336.

**Customer Segmentation**
- Selected cluster count: 3.
- Silhouette score: 0.1441.

These results are exploratory model evaluation results and should not be interpreted as production performance guarantees.

## 8. Security and Reliability

- Credentials and sensitive configuration are managed through environment variables.
- `.env` files are excluded from version control.
- Protected API routes use API-key authentication.
- Request rate limiting is implemented.
- Document content is treated as untrusted input.
- Prompt-injection and PII guardrails are implemented.
- Sensitive agent operations use a human approval workflow.
- Agent execution steps and actions are recorded through audit logging.
- Token, step, and execution limits help control agent resource usage.

The current rate limiter uses in-memory state and is intended for the current application setup. Distributed production deployments require a shared rate-limiting mechanism.

## 9. Known Limitations

- OCR for scanned PDF documents is not currently supported.
- RAG answer relevancy and context precision require further improvement.
- Three questions in the latest RAGAS evaluation scored below 0.85 faithfulness.
- Customer segmentation currently shows relatively weak cluster separation.
- Revenue prediction holdout performance requires further improvement.
- A fair same-split benchmark is required before claiming that DistilBERT outperforms the TF-IDF baseline.
- The in-memory rate limiter is not a distributed production solution.
- Production deployment requires further scalability, monitoring, and security validation.
- AI-generated outputs should be reviewed before important business decisions.

## 10. Future Improvements

- Improve RAG answer relevance and retrieval precision.
- Add OCR support for scanned documents.
- Improve predictive model generalization.
- Improve customer segmentation quality.
- Complete a fair same-split NLP benchmark.
- Introduce distributed rate limiting.
- Enhance agent monitoring and evaluation.
- Expand end-to-end integration testing.
- Improve frontend usability and production deployment readiness.

## 11. Project Objective

The objective of this project is to demonstrate an integrated enterprise AI platform that combines data engineering, predictive analytics, NLP, structured document intelligence, hybrid RAG, and autonomous business operations with human oversight.

The platform demonstrates how enterprise data and knowledge can be used to support customer intelligence, operational decision-making, and controlled AI-assisted workflows.

---

**Project Name:** Enterprise AI Customer Intelligence & Operations Platform  
**Organization:** Rovika Technologies  
**Version:** 1.0