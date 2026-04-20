# Small Business Customer Feedback Analyzer

A beginner-friendly portfolio project that turns customer reviews or survey comments into:
- sentiment labels
- issue categories
- basic business recommendations
- downloadable analyzed data

This project is designed to be easy to explain in interviews and easy to extend later.

## Features
- Upload CSV or Excel files
- Uses a sample dataset if you do not upload your own
- Rule-based sentiment analysis
- Keyword-based issue categorization
- Dashboard with metrics and charts
- Recommendations tab for action items
- Download analyzed results as CSV

## Folder structure
```text
customer_feedback_analyzer/
├── app.py
├── feedback_analyzer.py
├── sample_feedback.csv
├── requirements.txt
└── README.md
```

## Recommended input columns
Only `text` is required. These names are auto-detected if present:
- text / review / comment / feedback / message / response
- rating / stars / score
- date / created_at / timestamp / review_date
- source / channel / platform
- review_id / id / ticket_id / record_id

## How to run
### 1. Create a virtual environment
On Windows PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the app
```bash
streamlit run app.py
```

## Good resume bullets for this project
- Built a customer feedback analysis dashboard in Python and Streamlit to transform raw reviews into sentiment trends, issue categories, and action-oriented recommendations.
- Designed a rule-based text analysis pipeline to classify customer comments by sentiment and business issue area, then exported cleaned results for reporting.
- Developed an interactive dashboard with file upload, filtering, KPI cards, charts, and CSV export to support business decision-making.

## Upgrade ideas
- Connect live Google Reviews or survey tools
- Add an LLM summarizer for monthly executive summaries
- Compare sentiment by store location or product line
- Add charts for repeat issues by week or channel
- Deploy the app publicly
