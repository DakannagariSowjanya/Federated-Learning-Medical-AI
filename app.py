
from flask import Flask, request, render_template_string
from PIL import Image
import torch
from torchvision import transforms
from model import load_model
from database import init_db, save_prediction, get_predictions, DATABASE
import sqlite3
import io

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

# Initialize the existing database
init_db()

# Load the trained model once
model, tokenizer, device = load_model()

LABELS = [
    "Normal",
    "Cardiomegaly",
    "Atelectasis",
    "Pleural Effusion"
]

IMAGE_SIZE = 384

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Get the actual number of saved predictions
def get_prediction_count():
    with sqlite3.connect(DATABASE) as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()
        return row[0]


# Shared dashboard styling
STYLE = """
<style>
:root {
    --bg: #f3f6fb;
    --card: #ffffff;
    --text: #17243b;
    --muted: #64748b;
    --primary: #1264e8;
    --border: #e2e8f0;
    --green: #0f9f78;
}
* { box-sizing: border-box; }
body {
    margin: 0;
    font-family: Inter, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
}
.navbar {
    background: white;
    border-bottom: 1px solid var(--border);
    padding: 17px 5%;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 15px;
    flex-wrap: wrap;
}
.brand {
    font-size: 20px;
    font-weight: 800;
    color: #1254b8;
}
.navlinks { display: flex; gap: 18px; flex-wrap: wrap; }
a { color: var(--primary); text-decoration: none; }
.navlinks a { font-weight: 600; font-size: 14px; }
.wrapper { max-width: 1100px; margin: 32px auto; padding: 0 18px; }
.eyebrow {
    color: var(--primary);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
h1 { font-size: clamp(27px, 4vw, 36px); margin: 8px 0; }
.subtitle { color: var(--muted); line-height: 1.6; }
.stats {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
    margin: 25px 0;
}
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 4px 15px #17243b08;
    min-width: 0;
}
.stat-label { color: var(--muted); font-size: 13px; }
.stat-value { font-size: 30px; font-weight: 800; margin-top: 10px; }
.layout {
    display: grid;
    grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
    gap: 20px;
    align-items: start;
}
h2 { font-size: 20px; margin: 0 0 8px; }
label { display: block; font-weight: 700; margin-top: 20px; font-size: 14px; }
input[type=file], textarea {
    width: 100%;
    margin-top: 9px;
    padding: 12px;
    border: 1px solid #cbd5e1;
    border-radius: 9px;
    background: white;
    font: inherit;
}
textarea { resize: vertical; }
button, .button {
    display: inline-block;
    border: 0;
    border-radius: 9px;
    background: var(--primary);
    color: white;
    padding: 13px 18px;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
    text-align: center;
}
button { width: 100%; margin-top: 20px; }
.secondary {
    background: #eaf1ff;
    color: #1254b8;
}
.result {
    margin-top: 22px;
    background: #f8fbff;
    border: 1px solid #dbeafe;
    padding: 18px;
    border-radius: 12px;
}
.top-label {
    padding: 12px;
    border-radius: 9px;
    background: #e8f7f1;
    color: #087654;
    margin: 15px 0;
    line-height: 1.5;
}
.score { margin: 17px 0; }
.score-head {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-size: 14px;
}
.bar {
    height: 9px;
    margin-top: 8px;
    background: #e3ebf8;
    border-radius: 20px;
    overflow: hidden;
}
.fill { height: 100%; background: var(--primary); border-radius: 20px; }
.record {
    border-top: 1px solid var(--border);
    padding: 15px 0;
}
.record:first-of-type { margin-top: 10px; }
.record-title { font-weight: 700; }
.record-date { color: var(--muted); font-size: 12px; margin-top: 5px; }
.record-scores { color: #475569; font-size: 13px; line-height: 1.7; margin-top: 7px; }
.empty {
    padding: 20px;
    background: #f8fafc;
    border-radius: 10px;
    color: var(--muted);
    margin-top: 16px;
}
.notice {
    font-size: 12px;
    line-height: 1.6;
    color: var(--muted);
    margin-top: 22px;
}
.error {
    color: #b91c1c;
    background: #fef2f2;
    border-radius: 9px;
    padding: 12px;
    margin-top: 15px;
}
.section-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 10px;
}
@media (max-width: 760px) {
    .stats { grid-template-columns: 1fr; }
    .layout { grid-template-columns: 1fr; }
    .wrapper { margin-top: 22px; }
    .card { padding: 18px; }
}
</style>
"""

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Federated Medical AI Dashboard</title>
""" + STYLE + """
</head>
<body>
<nav class="navbar">
    <div class="brand">✚ Federated Medical AI</div>
    <div class="navlinks">
        <a href="/">Dashboard</a>
        <a href="/history">Prediction History</a>
    </div>
</nav>

<main class="wrapper">
    <div class="eyebrow">Medical AI research prototype</div>
    <h1>Welcome to your dashboard</h1>
    <p class="subtitle">
        Explore experimental chest X-ray model outputs using your
        trained multimodal FedAvg model.
    </p>

    <section class="stats">
        <div class="card">
            <div class="stat-label">Total saved predictions</div>
            <div class="stat-value">{{ total }}</div>
        </div>
        <div class="card">
            <div class="stat-label">Output labels</div>
            <div class="stat-value">4</div>
        </div>
        <div class="card">
            <div class="stat-label">Inference device</div>
            <div class="stat-value" style="font-size:24px">{{ device_name }}</div>
        </div>
    </section>

    <section class="layout">
        <div class="card">
            <h2>Analyze a chest X-ray</h2>
            <p class="subtitle">
                Upload an image and optionally provide its associated report.
            </p>

            <form method="POST" enctype="multipart/form-data">
                <label for="xray">Chest X-ray image</label>
                <input id="xray" type="file" name="xray"
                       accept=".png,.jpg,.jpeg" required>

                <label for="report">Medical report (optional)</label>
                <textarea id="report" name="report" rows="4"
                    placeholder="Enter associated report text..."></textarea>

                <button type="submit">Analyze Image</button>
            </form>

            {% if error %}
                <div class="error">{{ error }}</div>
            {% endif %}

            <p class="notice">
                Research prototype only. Do not use these scores for
                diagnosis or treatment decisions.
            </p>
        </div>

        <div class="card">
            <h2>Latest model output</h2>

            {% if results %}
                <p class="subtitle">
                    Scores returned by the model for your latest upload.
                </p>

                <div class="top-label">
                    <strong>Highest-scoring label:</strong><br>
                    {{ top_label }} — {{ top_score }}%
                    <div class="notice">
                        This is only the highest model score, not a diagnosis.
                    </div>
                </div>

                {% for item in results %}
                    <div class="score">
                        <div class="score-head">
                            <strong>{{ item.label }}</strong>
                            <span>{{ item.score }}%</span>
                        </div>
                        <div class="bar">
                            <div class="fill"
                                 style="width: {{ item.score }}%"></div>
                        </div>
                    </div>
                {% endfor %}
            {% else %}
                <div class="empty">
                    <strong>No new result yet</strong>
                    <p>Upload an image to display the four model output scores.</p>
                </div>
            {% endif %}
        </div>
    </section>

    <section class="card" style="margin-top:20px">
        <div class="section-head">
            <h2>Recent predictions</h2>
            <a class="button secondary" href="/history">View all history</a>
        </div>

        {% if recent %}
            {% for prediction in recent %}
                <div class="record">
                    <div class="record-title">
                        Prediction #{{ prediction.id }}
                    </div>
                    <div class="record-date">{{ prediction.created_at }}</div>
                    <div class="record-scores">
                        {% for item in prediction.scores %}
                            {{ item.label }}: {{ item.score }}%{% if not loop.last %} · {% endif %}
                        {% endfor %}
                    </div>
                </div>
            {% endfor %}
        {% else %}
            <div class="empty">Your saved predictions will appear here.</div>
        {% endif %}
    </section>
</main>
</body>
</html>
"""

HISTORY_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prediction History</title>
""" + STYLE + """
</head>
<body>
<nav class="navbar">
    <div class="brand">✚ Federated Medical AI</div>
    <div class="navlinks">
        <a href="/">Dashboard</a>
        <a href="/history">Prediction History</a>
    </div>
</nav>

<main class="wrapper">
    <div class="eyebrow">Saved records</div>
    <h1>Prediction History</h1>
    <p class="subtitle">
        Review the output scores saved by this local application.
    </p>

    <div class="card">
        <div class="section-head">
            <h2>{{ total }} saved predictions</h2>
            <a class="button secondary" href="/">Analyze another image</a>
        </div>

        {% if predictions %}
            {% for prediction in predictions %}
                <div class="record">
                    <div class="record-title">
                        Prediction #{{ prediction.id }}
                    </div>
                    <div class="record-date">{{ prediction.created_at }}</div>
                    {% for item in prediction.scores %}
                        <div class="score">
                            <div class="score-head">
                                <strong>{{ item.label }}</strong>
                                <span>{{ item.score }}%</span>
                            </div>
                            <div class="bar">
                                <div class="fill"
                                     style="width: {{ item.score }}%"></div>
                            </div>
                        </div>
                    {% endfor %}
                </div>
            {% endfor %}
        {% else %}
            <div class="empty">No predictions have been saved yet.</div>
        {% endif %}
    </div>

    <p class="notice">
        These records contain model output scores and timestamps.
        They are not verified diagnoses.
    </p>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    results = None
    error = None

    if request.method == "POST":
        uploaded = request.files.get("xray")
        report = request.form.get("report", "").strip()

        if not uploaded or not uploaded.filename:
            error = "Please select an X-ray image."
        else:
            try:
                image_bytes = uploaded.read()

                if not image_bytes:
                    raise ValueError("The uploaded image is empty.")

                image = Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")

                image_tensor = image_transform(
                    image
                ).unsqueeze(0).to(device)

                if not report:
                    report = "[NO REPORT AVAILABLE]"

                encoded = tokenizer(
                    report,
                    padding="max_length",
                    truncation=True,
                    max_length=256,
                    return_tensors="pt"
                )

                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)

                model.eval()
                with torch.inference_mode():
                    logits = model(
                        image_tensor,
                        input_ids,
                        attention_mask
                    )

                    if isinstance(logits, (tuple, list)):
                        logits = logits[0]

                    probabilities = torch.sigmoid(
                        logits
                    ).squeeze(0)

                    results = [
                        {
                            "label": label,
                            "score": round(
                                probabilities[i].item() * 100, 2
                            )
                        }
                        for i, label in enumerate(LABELS)
                    ]

                # Save the output scores in the existing SQLite database.
                save_prediction(results)

            except Exception:
                app.logger.exception("Prediction failed")
                results = None
                error = (
                    "Prediction failed. Please check the terminal "
                    "for the detailed error."
                )

    recent = get_predictions(limit=5)
    total = get_prediction_count()

    top_label = None
    top_score = None

    if results:
        top_result = max(results, key=lambda item: item["score"])
        top_label = top_result["label"]
        top_score = top_result["score"]

    return render_template_string(
        DASHBOARD_HTML,
        results=results,
        error=error,
        recent=recent,
        total=total,
        device_name=str(device).upper(),
        top_label=top_label,
        top_score=top_score
    )


@app.route("/history")
def history():
    predictions = get_predictions(limit=100)
    total = get_prediction_count()

    return render_template_string(
        HISTORY_HTML,
        predictions=predictions,
        total=total
    )


@app.errorhandler(413)
def file_too_large(_error):
    return (
        "Image is too large. Maximum upload size is 12 MB.",
        413
    )


if __name__ == "__main__":
    app.run(debug=True)
