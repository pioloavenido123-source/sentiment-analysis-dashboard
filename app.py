import os
import json
import httpx
import asyncio
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import io
import csv

app = FastAPI(
    title="Sentiment Analysis Dashboard",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "https://ollama.com/v1")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")
MODEL = os.getenv("MODEL", "deepseek-v4-flash")

SYSTEM_PROMPT = """You are a sentiment analysis engine. For each text entry, return a JSON object with:
- "sentiment": one of "positive", "negative", or "neutral"
- "confidence": integer 0-100 (how confident you are)
- "key_phrases": array of 1-3 short phrases from the text that drove the sentiment

Return ONLY a JSON array of objects, one per text entry, in the same order. No markdown, no explanation, just the JSON array.

Example input: ["The food was amazing!", "Terrible service, waited an hour."]
Example output: [{"sentiment":"positive","confidence":95,"key_phrases":["food was amazing"]},{"sentiment":"negative","confidence":90,"key_phrases":["terrible service","waited an hour"]}]"""


async def analyze_batch(texts: list[str]) -> list[dict]:
    """Analyze a batch of texts using the LLM."""
    results = []
    batch_size = 25
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        user_msg = json.dumps(batch, ensure_ascii=False)

        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{OLLAMA_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {OLLAMA_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "max_tokens": 4000,
                },
            )

        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"LLM API error: {resp.text}")

        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()

        # Handle reasoning field fallback (deepseek sometimes puts content there)
        if not content and "reasoning" in data["choices"][0]["message"]:
            content = data["choices"][0]["message"]["reasoning"].strip()

        # Strip markdown code fences if present
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        # Extract JSON array by finding first [ and last ]
        if "[" in content and "]" in content:
            start = content.index("[")
            end = content.rindex("]") + 1
            content = content[start:end]

        try:
            batch_results = json.loads(content)
        except json.JSONDecodeError:
            raise HTTPException(status_code=500, detail=f"Failed to parse LLM response: {content[:200]}")

        # Validate and normalize
        for j, r in enumerate(batch_results):
            if isinstance(r, dict):
                sentiment = r.get("sentiment", "neutral").lower()
                if sentiment not in ("positive", "negative", "neutral"):
                    sentiment = "neutral"
                results.append({
                    "text": batch[j] if j < len(batch) else "",
                    "sentiment": sentiment,
                    "confidence": min(max(int(r.get("confidence", 50)), 0), 100),
                    "key_phrases": r.get("key_phrases", [])[:3],
                })
            else:
                results.append({
                    "text": batch[j] if j < len(batch) else "",
                    "sentiment": "neutral",
                    "confidence": 50,
                    "key_phrases": [],
                })

    return results


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL, "max_entries": 500, "features": ["date-support", "history", "progress"]}


@app.get("/", response_class=HTMLResponse)
async def index():
    return Path("templates/index.html").read_text()


@app.post("/analyze")
async def analyze(text: str = Form(...), dates: str = Form(default="")):
    """Analyze pasted text. Each line is treated as a separate entry.
    Optionally include dates (one per line, same order as text entries).
    """
    # Split by newlines, filter empty
    entries = [line.strip() for line in text.strip().split("\n") if line.strip()]

    if not entries:
        raise HTTPException(status_code=400, detail="No text entries provided")

    if len(entries) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 entries allowed")

    # Parse optional dates
    date_list = []
    if dates.strip():
        date_list = [line.strip() for line in dates.strip().split("\n") if line.strip()]

    results = await analyze_batch(entries)

    # Attach dates if provided
    for i, r in enumerate(results):
        if i < len(date_list):
            r["date"] = date_list[i]
        else:
            r["date"] = None

    # Compute aggregate stats
    total = len(results)
    positive = sum(1 for r in results if r["sentiment"] == "positive")
    negative = sum(1 for r in results if r["sentiment"] == "negative")
    neutral = sum(1 for r in results if r["sentiment"] == "neutral")

    # Top key phrases by sentiment
    phrase_counts = {}
    for r in results:
        for phrase in r["key_phrases"]:
            key = phrase.lower().strip()
            if key:
                phrase_counts[key] = phrase_counts.get(key, 0) + 1
    top_phrases = sorted(phrase_counts.items(), key=lambda x: x[1], reverse=True)[:15]

    # Sentiment over time (if dates provided)
    time_series = []
    if any(r["date"] for r in results):
        # Group by date
        date_groups = {}
        for r in results:
            d = r["date"] or "Unknown"
            if d not in date_groups:
                date_groups[d] = {"positive": 0, "negative": 0, "neutral": 0, "total": 0}
            date_groups[d][r["sentiment"]] += 1
            date_groups[d]["total"] += 1

        # Sort by date
        sorted_dates = sorted(date_groups.keys())
        time_series = [
            {
                "date": d,
                "positive": date_groups[d]["positive"],
                "negative": date_groups[d]["negative"],
                "neutral": date_groups[d]["neutral"],
                "total": date_groups[d]["total"],
                "positive_pct": round(date_groups[d]["positive"] / date_groups[d]["total"] * 100, 1) if date_groups[d]["total"] else 0,
                "negative_pct": round(date_groups[d]["negative"] / date_groups[d]["total"] * 100, 1) if date_groups[d]["total"] else 0,
                "neutral_pct": round(date_groups[d]["neutral"] / date_groups[d]["total"] * 100, 1) if date_groups[d]["total"] else 0,
            }
            for d in sorted_dates
        ]

    return JSONResponse({
        "total": total,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "positive_pct": round(positive / total * 100, 1),
        "negative_pct": round(negative / total * 100, 1),
        "neutral_pct": round(neutral / total * 100, 1),
        "top_phrases": [{"phrase": p, "count": c} for p, c in top_phrases],
        "time_series": time_series,
        "has_dates": len(time_series) > 0,
        "results": results,
    })


@app.get("/export")
async def export_csv(results: str = ""):
    """Export results as CSV download."""
    data = json.loads(results)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Text", "Sentiment", "Confidence (%)", "Key Phrases", "Date"])
    for r in data:
        writer.writerow([
            r["text"],
            r["sentiment"],
            r["confidence"],
            "; ".join(r["key_phrases"]),
            r.get("date", "") or "",
        ])
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sentiment_analysis.csv"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9019)