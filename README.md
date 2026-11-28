
# AI-Powered Business Intelligence & Customer Analytics Platform

🚀 **Live Dashboard:** [View AI Business Intelligence Dashboard](https://ai-powered-business-analytics-dashboard.streamlit.app)

📂 **GitHub Repository:** [View Source Code](https://github.com/shubhank7379/ai-powered-business-intelligence)

An end-to-end Business Intelligence platform featuring interactive dashboards, customer segmentation, machine learning, anomaly detection, and a Gemini-powered AI assistant.


## Project Overview

This project analyses the Online Retail II dataset to understand sales performance, customer purchasing behaviour, customer segmentation, and revenue trends.

It integrates Python-based data processing, SQL analytics, machine learning, Streamlit dashboards, and Google's Gemini API to provide an interactive business intelligence solution.

## Key Features

- **Data Cleaning & Processing:** Handles missing values, duplicate records, cancelled transactions, and data quality issues.
- **Exploratory Data Analysis:** Examines sales trends, customer behaviour, product performance, and geographical distribution.
- **SQL Analytics:** Performs business analysis using SQL queries and advanced analytical techniques.
- **Customer Segmentation:** Uses RFM (Recency, Frequency, Monetary) analysis to identify customer groups.
- **Machine Learning:** Applies K-Means clustering to identify customer purchasing patterns.
- **Cohort Analysis:** Analyses customer retention and purchasing behaviour over time.
- **Revenue Anomaly Detection:** Identifies unusual monthly revenue fluctuations.
- **Interactive Dashboard:** Provides dynamic filters, KPIs, and visual analytics through Streamlit and Plotly.
- **AI Business Assistant:** Uses Google Gemini API to answer business questions and generate data-driven recommendations.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Database | SQL, SQLite, SQLAlchemy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, K-Means |
| Dashboard | Streamlit |
| Generative AI | Google Gemini API |
| Model Persistence | Joblib |
| Notebook | Jupyter Notebook |
| Version Control | Git, GitHub |

## Project Structure

```text
ai-business-intelligence/
│
├── app/
│   ├── ai_assistant.py
│   ├── analytics.py
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── business_analytics.db
│
├── models/
│   ├── customer_scaler.joblib
│   ├── kmeans_customer_model.joblib
│   └── model_config.json
│
├── Notebook/
│   └── 01_Exploratory_Data_Analysis.ipynb
│
├── src/
│   ├── ai_integration/
│   ├── customer_analytics/
│   ├── database/
│   ├── data_processing/
│   ├── model_training/
│   ├── sql/
│   └── validation/
│
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset

**Dataset:** Online Retail II

The dataset contains historical retail transactions from December 2009 to December 2011.

- Original records: 1,067,371
- Records after duplicate removal: 1,033,036
- Valid sales records: 1,007,913
- Countries represented: 43

The original dataset is not included in this repository because of its size.

## Key Business Insights

The following metrics were obtained from the analysed dataset:

| Business Metric | Result |
|---|---:|
| Total Revenue | £20,476,260.45 |
| Total Orders | 40,077 |
| Identified Customers | 5,878 |
| Average Order Value | £510.92 |
| United Kingdom Revenue | £17,410,196.12 |
| UK Revenue Contribution | 85.03% |

### Customer Segmentation

- Identified a Champions segment containing 1,289 customers.
- Champions contributed 68.03% of identified-customer revenue.
- Applied RFM analysis to understand customer purchasing behaviour.
- Used K-Means clustering to identify four customer groups.

### Revenue Anomaly Detection

Identified unusual monthly revenue fluctuations, including significant increases during October and November 2010 and October and November 2011.

December 2011 was treated as an incomplete month to avoid misleading anomaly results.

## AI Business Assistant

The platform integrates Google's Gemini API to provide a conversational interface for business analysis.

The assistant can help users:

- Understand business performance.
- Identify top-performing countries and customer segments.
- Interpret analytical results.
- Explore customer retention opportunities.
- Generate business recommendations based on available analytics context.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ai-business-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get an API key from Google AI Studio.

Never upload your actual API key or `.env` file to GitHub.

### 6. Add the dataset

Place the Online Retail II Excel dataset inside:

```text
data/raw/online_retail_II.xlsx
```

The database and processed outputs are generated or used by the project's data-processing scripts.

### 7. Run the dashboard

From the project root:

```bash
python -m streamlit run app/dashboard.py
```

The dashboard will open in your browser.

## Testing

Run the project tests from the root directory:

```bash
python -m tests.test_analytics
python -m tests.test_ai_assistant
python -m tests.test_analytics_context
python -m tests.test_anomaly_detection
python -m tests.test_gemini
```

Note: The Gemini API test requires a valid API key and network access. Temporary API availability errors may occur.

## Future Improvements

- Add automated data refresh pipelines.
- Improve AI response reliability with retry handling.
- Introduce more advanced customer lifetime value analysis.
- Add predictive sales forecasting.
- Improve dashboard performance for larger datasets.
- Expand business analytics with additional KPIs.

## Author

Developed as a practical Business Intelligence and Data Analytics project integrating data engineering, analytics, machine learning, and Generative AI.