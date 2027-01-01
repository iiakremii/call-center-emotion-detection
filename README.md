<div align="center">

# Emotion Detection in Tunisian Call-Center Conversations

**A speech, prosody and language pipeline with a supervisor dashboard, evaluated against a measured human ceiling**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-database-4169E1?logo=postgresql&logoColor=white)

Final-year engineering project (PFE), ESPRIT, 2025/2026, hosted by 3S

</div>

---

<p align="center">
  <a href="docs/demo.gif"><img src="docs/demo.gif" alt="Supervisor dashboard: customer mood for each call, explained verdicts, review queue and advisor scores" width="760"></a>
  <br>
  <b><a href="https://github.com/iiakremii/call-center-emotion-detection/raw/main/docs/demo.mp4">Download the full-quality video</a></b> (20 seconds, no sound)
  <br>
  <sub>Names and recording numbers are blurred.</sub>
</p>

> [!NOTE]
> This is the **public version** of the project. The call recordings, transcripts, human labels and trained model are not included, because they come from real customer calls. The code is complete, and you can use it with your own recordings and labels.

## Contents

1. [The problem](#the-problem)
2. [What the system does](#what-the-system-does)
3. [Results](#results)
4. [Architecture](#architecture)
5. [The analysis pipeline](#the-analysis-pipeline)
6. [The dashboard](#the-dashboard)
7. [Data model](#data-model)
8. [HTTP API](#http-api)
9. [Getting started](#getting-started)
10. [Ground truth and evaluation](#ground-truth-and-evaluation)
11. [Repository structure](#repository-structure)
12. [Limitations](#limitations)
13. [Data privacy](#data-privacy)

## The problem

A call center records every call but can only re-listen to a few. A customer who hangs up angry without filing a complaint leaves no trace. This project finds those calls automatically, for every recording, under difficult conditions:

| Difficulty | Why it matters |
|---|---|
| **Language** | Tunisian darija mixed with French words, with very few language resources |
| **Audio** | 8 kHz telephone speech, band-limited and noisy |
| **Meaning** | The same sentence can be calm or furious: the emotion is in the voice |
| **Hardware** | Everything runs on one laptop GPU with 4 GB of memory |

## What the system does

- Splits each call into 10-second windows and labels the **customer's** emotion: Negative, Neutral or Positive, with an intensity.
- Produces a complaint score and a stress curve across the call.
- Flags the calls that deserve a supervisor's attention and sorts them in a review queue.
- Explains its verdicts, and optionally writes a supervisor report in French.
- Shows everything in a web dashboard, with live progress while a call is analysed.

## Results

Measured with leave-one-call-out cross-validation on **737 segments from 36 calls**, labelled by a person listening to the audio.

| Metric | Value |
|---|---|
| Cohen's κ (segment level) | **0.4678** |
| Human ceiling (agreement between two annotators) | 0.6206 |
| Macro F1 / balanced accuracy | 0.500 / 0.517 |
| Accuracy | 0.73 |
| Recall: Neutral / Negative / Positive | 0.91 / 0.64 / 0.00 |
| **Review-worthy call flagging** | **κ = 0.499, 80% accuracy** |

```mermaid
xychart-beta
  title "Agreement with the human labels (Cohen's kappa)"
  x-axis ["Hand rules", "RF, 12 features", "RF + eGeMAPS", "Human ceiling"]
  y-axis "kappa" 0 --> 0.7
  bar [0.025, 0.402, 0.468, 0.621]
```

**Main finding: in this dialect and on this channel, the emotion is in the voice, not the words.** Acoustic features drive 92% of the model's decisions, and text drives under 1%.

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI["React dashboard"]
  end
  subgraph Server["FastAPI backend"]
    API["REST API and JWT sign-in"]
    WS["WebSocket progress"]
    Q["Single worker<br/>one call at a time"]
  end
  subgraph ML["ML pipeline (scripts/)"]
    RUN["pipeline_runner.py"]
  end
  DB[("PostgreSQL or SQLite")]
  LLM["Qwen 2.5 3B<br/>through Ollama"]
  UI <-->|HTTP| API
  WS -->|live stages| UI
  API --> Q --> RUN
  RUN -->|events| WS
  RUN -.->|optional| LLM
  API <--> DB
  Q --> DB
```

The worker is single on purpose: a 4 GB GPU can only hold one analysis at a time.

## The analysis pipeline

```mermaid
flowchart TD
  A(["Stereo call recording"]) --> B["Extract the customer channel"]
  B --> C["Clean the audio"]
  C --> D["Transcribe the whole call<br/>faster-whisper large-v3-turbo, INT8"]
  D --> E["Free the GPU"]
  E --> F["Cut into 10-second windows"]
  F --> G["Text sentiment<br/>TuniBERT"]
  F --> H["Complaint score<br/>XLM-R zero-shot NLI"]
  F --> I["Prosody<br/>pitch, energy, jitter, rate"]
  F --> J["88 acoustic features<br/>openSMILE eGeMAPS"]
  G --> K{{"Random forest fusion<br/>100 features"}}
  H --> K
  I --> K
  J --> K
  K --> L["Emotion and intensity per window"]
  L --> M["Call summary and stress curve"]
  M -.-> N["Explanation per segment<br/>Qwen, experimental"]
  M -.-> O["Supervisor report in French<br/>Qwen, experimental"]
```

Keeping the models within 4 GB depends on the order in which they use the GPU:

```mermaid
sequenceDiagram
  participant P as Pipeline
  participant W as faster-whisper
  participant G as GPU, 4 GB
  participant E as Emotion models
  P->>W: load, about 2 GB
  W->>G: allocate
  P->>W: transcribe the whole file
  W-->>P: words with timestamps
  P->>W: unload
  G-->>W: memory released
  P->>E: load TuniBERT and NLI
  E->>G: allocate
  E-->>P: signals for each window
```

The trained model is not included here. Without it, the pipeline falls back to hand-written rules, which are much weaker (κ = 0.025). To get results like the ones above, label your own calls and run `scripts/train_fusion.py`.

## The dashboard

| Page | Purpose |
|---|---|
| Dashboard | Overall figures and analytics |
| Review queue | Calls sorted by how much they need attention |
| Calls | All recordings, upload and analysis |
| Call detail | Waveform, emotion timeline, transcript, explanation and PDF export |
| Agents | Calls and performance for each agent |
| Contacts | Customer history and repeat callers |
| Analyses | Trends and model reliability, including κ and the human ceiling |
| Settings | Options such as the language model provider |

Agents have their own read-only space, limited to their own calls. Supervisors can mark a verdict as right or wrong, and that feedback can be exported to CSV.

## Data model

```mermaid
erDiagram
  AGENT ||--o{ CALL : handles
  CONTACT |o--o{ CALL : makes
  CALL ||--o| REPORT : has
  CALL ||--o{ SEGMENT : contains
  CALL ||--o| FEEDBACK : receives
  CALL ||--o{ NOTIFICATION : triggers
  AGENT |o--o{ ADMIN : "signs in as"
  AGENT {
    int id PK
    string name
    string identifier
  }
  CONTACT {
    int id PK
    string name
    string phone
  }
  CALL {
    int id PK
    int agent_id FK
    int contact_id FK
    string audio_path
    float duration
    string status
  }
  SEGMENT {
    int id PK
    int call_id FK
    int idx
    string emotion
    string intensity
    float complaint_score
    json prosody_json
  }
  REPORT {
    int id PK
    int call_id FK
    json summary_json
    json complaint_json
    text summary_fr
  }
  FEEDBACK {
    int call_id PK
    string verdict
    string corrected_emotion
  }
  NOTIFICATION {
    int id PK
    int call_id FK
    bool read
  }
  ADMIN {
    int id PK
    string username
    string role
    int agent_id FK
  }
```

A call moves through four states:

```mermaid
stateDiagram-v2
  [*] --> new
  new --> analyzing: analyse
  analyzing --> analyzed: success
  analyzing --> error: failure
  error --> analyzing: try again
  analyzed --> analyzing: analyse again
```

## HTTP API

Interactive documentation is available at `http://localhost:8000/docs` while the backend runs.

| Area | Main routes |
|---|---|
| Sign-in | `POST /auth/login`, `GET /auth/me` |
| Calls | `GET /calls`, `GET /calls/{id}`, `POST /calls/upload`, `POST /calls/{id}/analyze` |
| Call files | `GET /calls/{id}/audio`, `GET /calls/{id}/report.pdf` |
| Feedback | `POST` and `DELETE /calls/{id}/feedback`, `GET /feedback/export.csv` |
| Agents | `GET /agents`, `GET /agents/{id}/performance`, `GET /agents/{id}/calls` |
| Contacts | `GET` and `POST /contacts`, `GET` and `PUT /contacts/{id}`, `POST /contacts/auto-link` |
| Overview | `GET /dashboard/stats`, `/dashboard/analytics`, `/dashboard/explainability`, `GET /queue` |
| Agent space | `GET /me`, `/me/calls`, `/me/performance` |
| Live progress | `WS /ws/calls/{id}` |

## Getting started

**You need:** Python 3.12, Node.js 20 or newer, FFmpeg on the PATH, an NVIDIA GPU with at least 4 GB, and [Ollama](https://ollama.com) for the optional explanations.

### 1. Pipeline

```bash
python -m venv venv
venv\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
ollama pull qwen2.5:3b

python scripts/demo.py --file path\to\call.wav
```

Keep `transformers` below version 5, as pinned in `requirements.txt`. Version 5 crashed this pipeline.

### 2. Backend

```bash
# keep the pipeline's venv active: the backend runs the pipeline in the same process
cd dashboard/backend
pip install -r requirements.txt
# create a .env file here, see the table below
python -m app.seed
uvicorn app.main:app
```

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL address, or `sqlite:///./dashboard.db` for a quick local test |
| `JWT_SECRET` | Long random value used to sign sessions |
| `ADMIN_USERNAME`, `ADMIN_PASSWORD` | First administrator, created by the seed. Choose your own password |
| `OLLAMA_HOST` | Ollama address, `http://localhost:11434` by default |
| `CORS_ORIGINS` | Dashboard address, `http://localhost:5173` by default |
| `AUDIO_POOL_DIR` | Folder with the call recordings |

### 3. Dashboard

```bash
cd dashboard/frontend
npm install
echo VITE_API_BASE=http://localhost:8000 > .env
npm run dev
```

Open `http://localhost:5173`. More detail, including a demo walkthrough, is in [`dashboard/README.md`](dashboard/README.md).

## Ground truth and evaluation

```mermaid
flowchart LR
  A["Real calls"] --> B["Labelled by ear<br/>annotate_audio.py"]
  B --> C["737 segments, 36 calls"]
  C --> D["Leave one call out"]
  D --> E["Train on 35 calls"] --> F["Test on the one left"]
  F --> D
  C --> G["Second blind annotator<br/>99 segments, 4 calls"] --> H["Human ceiling: 0.6206"]
```

- Labels come from **listening**, never from reading the transcript.
- No call is ever in both the training and the test set.
- κ is always reported next to macro F1 and balanced accuracy, because 55% of the segments are Neutral.

| Script | Role |
|---|---|
| `scripts/annotate_audio.py` | Label calls by ear, including blind second passes |
| `scripts/train_fusion.py` | Train the fusion model |
| `scripts/evaluate_metrics.py` | Compute the metrics |
| `scripts/explain_model.py` | Measure what drives the decisions |
| `scripts/ceiling_compare.py` | Compare the model with the human ceiling |

## Repository structure

```text
scripts/            Pipeline, training, annotation and evaluation
dashboard/
  backend/          FastAPI application, database models, migrations, tests
  frontend/         React, Vite and Tailwind dashboard
requirements.txt    Packages for the pipeline
```

These folders are ignored by Git, and you create them yourself:

```text
data/raw_calls/      Your call recordings
data/ground_truth/   Your labels, written by annotate_audio.py
models/              Your trained model, written by train_fusion.py
```

## Limitations

- **Positive emotion is not detected** (recall 0.00). It is rare in the data, and humans agree on it only about a third of the time.
- The fine emotions, explanations and French reports are **experimental**. No labelled data exists to check them.
- The model is a below-human helper. It should guide a supervisor, not judge a customer or an agent on its own.
- Calls come from recorded files. There is no live link to a telephone system.
- The progress WebSocket has no authentication, so the dashboard should stay on a trusted network.

## Data privacy

The project was built on real customer conversations, so nothing that comes from them is published here: no audio, transcripts, labels, file names or trained model. Call numbers in the scripts are made up. If you use this code with your own calls, keep that data out of Git too. The `.gitignore` file already helps with that.
