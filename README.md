# Sentiment Analysis Dashboard

AI-powered sentiment analysis tool that classifies text as positive, negative, or neutral using deepseek-v4-flash on Ollama Cloud. Built with Python FastAPI, Chart.js, and Docker.

## Features

- Paste any batch of text (reviews, feedback, social media posts)
- AI classifies each entry as positive, negative, or neutral
- Confidence score (0-100%) for each classification
- Key phrase extraction showing what drove the sentiment
- Interactive dashboard with:
  - Doughnut chart showing sentiment breakdown
  - Bar chart showing confidence distribution
  - Phrase cloud of top sentiment-driving phrases
  - Sortable results table
- Export results as CSV
- Handles up to 500 entries per analysis
- Batch processing (25 entries per LLM call) for efficiency

## Tech Stack

- **Backend:** Python FastAPI
- **AI Model:** deepseek-v4-flash via Ollama Cloud
- **Frontend:** Vanilla HTML/CSS/JS + Chart.js
- **Deployment:** Docker, Caddy reverse proxy, Cloudflare TLS

## Setup

1. Copy `.env.example` to `.env` and add your Ollama Cloud API key
2. Build and run with Docker:
   ```bash
   docker build -t sentiment-dashboard .
   docker run -d -p 127.0.0.1:9019:9019 --env-file .env sentiment-dashboard
   ```
3. Access at `http://localhost:9019`

## Architecture

```
Browser → Caddy (port 80) → FastAPI backend (port 9019, Docker) → deepseek-v4-flash (Ollama Cloud)
```

1. User pastes text entries (one per line)
2. Backend splits into entries and batches (25 per batch)
3. Each batch sent to deepseek-v4-flash with classification prompt
4. LLM returns JSON: sentiment, confidence, key phrases
5. Backend compiles aggregate stats (percentages, top phrases)
6. Frontend renders interactive charts and table