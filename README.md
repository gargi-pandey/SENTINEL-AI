# Sentinel AI

**A local face-detection and face-matching dashboard for reviewing webcam, image, and video inputs.**

[![Python 3.9](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-3.x-black.svg)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

## Introduction

Sentinel AI is a local Python web app for exploring a face-review workflow. It can read a camera connected to the computer running the server, or accept an image or video upload. It locates faces, compares them with locally prepared FaceNet galleries, then presents candidate results in a browser dashboard. Detection records are stored in SQLite, and face crops are saved locally for review.

The goal is to bring input, matching, and result review into one place—not to make decisions about people automatically. The normal, criminal, and unknown labels describe how a result compares with the configured galleries; they are not verified legal facts.

> **Important:** A face match is a similarity result, not proof of identity, criminal history, or guilt. Do not use Sentinel AI as the sole basis for a decision about a person. Results need independent human verification.

## Table of Contents

- [Introduction](#introduction)
- [Quick Start](#quick-start)
- [Screenshots](#screenshots)
- [How Sentinel AI Works](#how-sentinel-ai-works)
- [Features](#features)
  - [Face detection and matching](#face-detection-and-matching)
  - [Dashboard and review](#dashboard-and-review)
  - [Mask and liveness checks](#mask-and-liveness-checks)
- [Detection and Matching](#detection-and-matching)
  - [Embeddings in plain language](#embeddings-in-plain-language)
  - [Web app thresholds and labels](#web-app-thresholds-and-labels)
  - [What a Criminal label does and does not mean](#what-a-criminal-label-does-and-does-not-mean)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
  - [Installation prerequisites](#installation-prerequisites)
  - [Clone the repository](#clone-the-repository)
  - [Create and activate a virtual environment](#create-and-activate-a-virtual-environment)
  - [Install Python dependencies](#install-python-dependencies)
  - [Configure environment variables](#configure-environment-variables)
  - [Prepare local profile data](#prepare-local-profile-data)
  - [Start the backend](#start-the-backend)
  - [Optional npm convenience commands](#optional-npm-convenience-commands)
- [Environment Variables](#environment-variables)
- [Usage Guide](#usage-guide)
- [HTTP API](#http-api)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

## Quick Start

This gets the Flask dashboard running locally. Face matching also needs the local gallery files described below; they are excluded from Git and are not supplied by a fresh clone.

**Before you begin:** use Python **3.9.13** (the version in `.python-version`). The pinned root dependencies are macOS-oriented and include `tensorflow-macos`. Live monitoring additionally needs a camera connected to the machine running Flask. You do not need Node.js to serve the dashboard.

From the repository root, create a virtual environment and install the model and web dependencies:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install Flask flask-cors python-dotenv psutil
```

Set a private Flask session key in a root `.env` file. Replace the placeholder with your own random value; do not commit the file:

```dotenv
FLASK_SECRET_KEY=replace_with_a_random_local_value
```

Supabase settings are optional for a local development session. To use Supabase authentication, install its client and configure the project URL and anon key as described in [Environment Variables](#environment-variables). The built-in offline sign-in fallback is not secure authentication.

For face matching, provide both local gallery files in `backend/`:

```text
backend/embeddings.pkl
backend/criminal_embeddings.pkl
```

Without these files the app may start, but the galleries are empty and it cannot return meaningful face matches. The identity database endpoints also need a populated SQLite `persons` table; the app only creates its detections table automatically. See [Prepare local profile data](#prepare-local-profile-data) for the expected dataset layout and generation scripts.

Start the app:

```bash
cd backend
python app.py
```

Open the sign-in page at <http://127.0.0.1:5001/auth/login>. After a session is established, the dashboard is at <http://127.0.0.1:5001/dashboard>. The health endpoint is <http://127.0.0.1:5001/api/health>.

## Screenshots

There are no verified screenshots of the current running Flask dashboard in the repository. `frontend/screen.png` is a static design reference, not a screenshot of the implemented app, so it is intentionally not shown here.

When genuine captures are available, place them in a dedicated folder such as `docs/screenshots/` and embed them with relative Markdown paths, for example:

```markdown
![Sentinel AI dashboard](docs/screenshots/dashboard.png)
```

## How Sentinel AI Works

The web application follows this path:

1. **An operator supplies input.** The dashboard can request a webcam stream or upload an image or video. The camera is opened by the Python server, so it must be connected to the machine running Flask.
2. **The application finds face regions.** Live camera frames use OpenCV's Haar cascade detector. Image and video uploads use MTCNN when it is installed; otherwise, the upload path falls back to the Haar cascade.
3. **A face crop is prepared.** The detected rectangle is cropped and resized to 160 × 160 pixels before it is sent to the FaceNet embedder.
4. **FaceNet creates an embedding.** An embedding is a list of numbers intended to represent facial features. The web app L2-normalizes the new embedding and compares it with the saved embeddings in `backend/embeddings.pkl` and `backend/criminal_embeddings.pkl`.
5. **The closest gallery entry is evaluated.** The app finds the smallest cosine distance in each gallery and applies the web app's normal-first decision rules. A close normal-gallery match is labelled `Normal`; otherwise, a close criminal-gallery match may be labelled `Criminal`; anything outside those limits is `Unknown`.
6. **Additional image checks run where implemented.** The webcam and still-image upload paths run simple image-based liveness and mask heuristics. Video uploads do not run those checks.
7. **The result is stored and shown.** The app saves a record in SQLite and, when possible, writes the face crop under `backend/detections/`. The dashboard fetches recent records and statistics, then displays rows, profile details, analytics, and browser-side alerts.

The uploaded-video path samples approximately one frame per second and records no more than one result per name for that video. This is offline processing, not a continuous video stream.

At startup, `backend/app.py` creates the SQLite `detections` table if needed. Each row can include a name, label, distance-derived confidence, raw distance, gallery source, crime-metadata text, input node, timestamp, date, hour, false-positive flag, and crop path. The row does not include the mask/liveness boolean values. Separately, `backend/DATABASE/model.py` defines `persons` and `embeddings` tables used by the alternate `face_recognition` pipeline.

## Features

### Face detection and matching

| Feature | What the operator sees | Why it is useful | How it works |
| --- | --- | --- | --- |
| Live camera monitoring | A stream from a camera connected to the Flask host, with boxes and labels drawn over detected faces. | Lets an operator observe the server's camera without first recording a clip. | OpenCV capture, Haar cascade detection, an MJPEG `/video_feed` response, and start/stop API routes. |
| Image analysis | A result list after submitting a JPG, JPEG, or PNG file. | Supports review of a still image without enabling a camera. | MTCNN is preferred when available; the Haar cascade is the fallback. Crops are embedded, compared, and recorded. |
| Video analysis | Results from an uploaded MP4, AVI, or MOV file. | Provides a lightweight way to inspect an existing video offline. | OpenCV samples roughly one frame per second and keeps at most one result for each name in that upload. |
| Gallery matching | A candidate name, category, distance-derived score, and gallery source. | Helps narrow a manual search to entries that are mathematically close to the submitted face crop. | The Flask app searches saved embeddings and retains the smallest cosine distance in each gallery. |
| Normal, Criminal, and Unknown labels | A category alongside each candidate result. | Separates matches to the two configured galleries from faces that do not cross a threshold. | The normal gallery is checked first, followed by the criminal gallery and the thresholds described in [Detection and Matching](#detection-and-matching). |
| Saved face crops | A crop associated with a stored detection, where writing the file succeeds. | Gives a reviewer an image to compare with the original input. | Crops are written to `backend/detections/`; the relative path is stored with the detection record. |

### Dashboard and review

| Feature | What the operator sees | Why it is useful | How it works |
| --- | --- | --- | --- |
| Dashboard summary | Counts for criminal profiles, normal profiles, and stored detections. | Provides a quick view of loaded galleries and recorded activity. | Profile counts come from loaded pickle galleries; the detection count comes from SQLite. |
| Recent detection table and live panel | Recent names, labels, timestamps, confidence-like scores, and source nodes. | Makes recent results available without manually opening database files. | The browser polls `/api/stats` and `/detections` every two seconds while the dashboard or live view is selected. |
| Identity database view | An intended list of names in the `persons` SQLite table, with criminal metadata where available. | Lets an operator inspect the records used by the profile-list API. | The data comes from SQLite, separately from the pickle galleries used for matching. A populated `persons` table is required. Current duplicate click handling makes this dashboard view unreliable. |
| Person profile modal | A profile summary, recent sightings, and available saved crops. | Gives context around a selected result. | The browser loads `/api/person/<name>` and uses the returned profile and detection data. |
| Analytics | Hour-of-day counts, a label breakdown, and a repeat-name list. | Helps summarize stored records at a glance. | The dashboard uses Chart.js from a CDN. The timeline groups records by hour; it is not restricted to the most recent 24 hours despite the UI heading. |
| Search and filters | Controls for searching detections by name and applying label/confidence filters. | Helps narrow a long detection list. | The API also supports date bounds, but some visible controls are not wired to those options and the Enter-key search handler is incomplete. |
| Theme preference | A dark or light dashboard theme. | Lets an operator choose a preferred display. | The choice is stored in browser `localStorage`. |
| Browser alerts | Checks recent records for criminal-labelled detections and can show a visual alert; audio can be enabled in the dashboard. | Draws attention to selected results while the dashboard is open. | Alerts are created in browser JavaScript. They are not an external notification service. |
| False-positive endpoint | An API caller can mark a stored detection as a false positive so it is excluded from normal detection queries. | Allows downstream tools to exclude a record judged incorrect. | `POST /api/detection/<id>/false_positive` exists; the dashboard does not currently expose a corresponding review control. |
| Forensic-style report | A browser-generated report can be printed or saved as PDF from the report generator. | Provides a convenient human-readable summary for review. | This is client-side presentation, not a signed, tamper-proof, or independently validated forensic record. The current dashboard navigation does not reliably expose the forensics view. |

### Mask and liveness checks

The Flask web app does **not** load a dedicated mask-classification or anti-spoofing neural network:

- **Mask heuristic:** the app examines the lower part of a face crop in HSV color space and compares the detected skin-color ratio with a fixed cutoff. This can be affected by lighting, skin tone, camera quality, and other objects.
- **Liveness heuristic:** the app checks Laplacian image variance as a basic sharpness/texture signal. A low score is labelled `SPOOF`; this is not reliable proof that a face is live or fake.
- **Operator feedback:** when an uploaded image result is flagged as a spoof, the browser can show an anti-spoof alert modal. This is a warning based on the heuristic, not a security guarantee.
- **Input differences:** these checks run for webcam detections and still-image uploads. Uploaded videos use a separate code path and do not run them.
- **Persistence caveat:** the SQLite detection schema does not store the `is_masked` and `is_spoof` boolean values. As a result, browser displays based on later database polling cannot reliably reconstruct those flags. Upload responses include them immediately, but stored records do not.

There is also a separate camera program in `backend/main.py` that can load optional `.h5` mask and anti-spoof models if a developer supplies them. Those models are not part of the Flask web app and are not included in the repository.

Other recognition code is also present outside the Flask request path. `backend/detector.py` provides frame, image, video, and camera helpers based on `face_recognition`/HOG and the separate SQLite embedding functions. The standalone programs under the repository root and in `backend/` contain additional camera loops, preprocessing, threshold experiments, and logging. They are separate prototypes with different code paths; their results and thresholds are not used by the browser dashboard.

## Detection and Matching

### Embeddings in plain language

FaceNet maps a cropped face to a vector of numbers called an **embedding**. Faces with similar embeddings should have smaller cosine distances. The web app compares an incoming embedding against every stored embedding in each gallery and uses the closest result.

The web app loads gallery data from:

- `backend/embeddings.pkl` — normal gallery
- `backend/criminal_embeddings.pkl` — criminal gallery

These are local binary files and are excluded by the repository's `.gitignore`. They must be prepared separately for meaningful identity comparisons. The app attempts to load them at startup; if loading fails, it continues with empty galleries.

### Web app thresholds and labels

In `backend/app.py`, the active web app uses these cosine-distance limits:

| Condition | Web app result |
| --- | --- |
| Best normal distance is below `0.58` | `Normal` |
| Otherwise, best criminal distance is below `0.40` | `Criminal` |
| Neither condition matches | `Unknown Person` / `Unknown` |

The normal gallery has priority: if its best distance is below `0.58`, the app chooses that result before considering a criminal-gallery match. Lower cosine distance means a closer vector match, but a threshold crossing does not establish who the person is.

The displayed `confidence` value is computed by a hand-written, piecewise conversion from distance. It is **not** a calibrated probability, a measured accuracy rate, or a guarantee that a match is correct. The standalone scripts use different thresholds and matching approaches; do not assume their scores are interchangeable with the Flask web app's scores.

### What a `Criminal` label does and does not mean

`Criminal` means the closest criminal-gallery embedding passed the web app's configured distance threshold under its normal-first rule. It does not confirm the person's identity, establish that a database record is accurate, or prove criminal conduct. An operator must verify the source data and result independently.

## Technology Stack

| Area | Technology | Role in this project |
| --- | --- | --- |
| Language | Python 3.9.13 | Runs the Flask server, image/video processing, matching, and data-preparation scripts. |
| Web backend | Flask | Serves Jinja templates, authentication routes, camera streaming, and JSON APIs. |
| Browser UI | Jinja2, HTML, CSS, and vanilla JavaScript | The dashboard is rendered by Flask from `backend/templates/` and styled/scripted from `backend/static/`. There is no separate React/Vite frontend build. |
| Face embeddings | `keras-facenet` and TensorFlow/Keras | Creates FaceNet embeddings from face crops in the Flask app and the embedding-generation script. |
| Face detection | OpenCV Haar cascades and MTCNN | Haar cascades are used for webcam input and as a fallback; MTCNN is preferred for uploads when available. |
| Matching math | NumPy and SciPy | Handles embedding arrays, normalization, and cosine-distance comparisons in the Flask app. |
| Image/video handling | OpenCV (`cv2`) | Reads webcam frames and uploaded files, resizes/crops faces, draws overlays, and encodes the MJPEG stream. |
| Detection storage | SQLite | Stores detections in `backend/face.db`. The separate `backend/DATABASE/` code also defines `persons` and `embeddings` tables. |
| Optional sign-in | Supabase Auth | Used only when the Supabase Python package and valid project environment variables are supplied. Without them, the current code has a development-only local-session fallback. |
| Charts | Chart.js | Loaded from a CDN by the dashboard to draw analytics charts. |
| Local styling assets | Google Fonts and Material Symbols | Loaded from external CDNs by the templates; the dashboard remains served locally, but these visual assets require network access. |

`face_recognition` is used by the separate SQLite population/detection pipeline. The primary Flask app does not use it to create its FaceNet matching embeddings.

## System Architecture

```mermaid
flowchart LR
    U[Operator in browser] -->|HTML, CSS, JavaScript| F[Flask app]
    F -->|Jinja templates and JSON APIs| U

    U -->|Upload image or video| API[Upload API]
    C[Camera on Flask host] -->|Frames| V[Camera capture and video_feed]
    U -->|Start/stop request| V

    API --> D[OpenCV / MTCNN face detection]
    V --> H[OpenCV Haar cascade detection]
    D --> P[Crop and resize face]
    H --> P
    P --> E[FaceNet embedding]
    E --> M[Cosine-distance matching]
    N[(normal embeddings pickle)] --> M
    CR[(criminal embeddings pickle)] --> M
    M --> R[Normal / Criminal / Unknown result]
    R --> S[(SQLite detections in face.db)]
    R --> I[Saved face crop]
    S -->|stats, history, profiles, analytics| F
    I -->|image URL| U

    POP[populate_db.py and DATABASE modules] -->|face_recognition embeddings| DB[(SQLite persons and embeddings)]
    DB -->|identity list endpoints| F

    AUTH[Optional Supabase Auth] -. sign-in when configured .-> F
```

The two SQLite embedding tables and the pickle galleries are separate data paths. The Flask match function reads the pickle galleries; the SQLite `persons` table supplies the identity-list endpoints. The separate `DATABASE/operations.py` matching function is not called by the primary Flask app.

## Project Structure

```text
.
├── backend/
│   ├── app.py                    # Primary Flask app, routes, matching, detection persistence
│   ├── auth.py                   # Login, signup, logout, optional Supabase integration
│   ├── embeddings.py             # Build FaceNet/MTCNN pickle galleries from image folders
│   ├── populate_db.py            # Populate the separate SQLite face_recognition database
│   ├── detector.py               # Separate face_recognition-based frame/image/video helpers
│   ├── face_detect.py            # MTCNN detection and image enhancement helper
│   ├── preprocess.py             # Face crop resizing and lighting normalization helper
│   ├── final_match.py            # Standalone webcam matching program; not the Flask app
│   ├── main.py                   # Separate standalone webcam pipeline
│   ├── main_backup.py            # Backup/alternate standalone implementation
│   ├── debug_distances.py        # Webcam utility for inspecting nearest gallery distances
│   ├── DATABASE/
│   │   ├── database.py           # SQLite connection helper
│   │   ├── model.py              # Creates persons and embeddings tables
│   │   └── operations.py         # Person/embedding storage and cosine-similarity lookup
│   ├── data/
│   │   └── criminals.json        # Local profile metadata used for criminal match details
│   ├── detections/               # Runtime face-crop output; ignored by Git
│   ├── uploads/                  # Temporary upload area used during processing
│   ├── known_faces/              # Local data directory; contents are not required by app.py
│   ├── static/
│   │   ├── css/style.css         # Dashboard styles and theme tokens
│   │   └── js/main.js            # Browser interactions, polling, uploads, alerts, charts
│   ├── templates/
│   │   ├── index.html            # Main dashboard
│   │   └── login.html            # Sign-in and account-creation page
│   ├── utils/logger.py           # CSV logging and crop helper for standalone pipeline
│   ├── test_*.py                 # Focused/manual scripts for alternate detection logic
│   ├── requirements.txt          # Backend/alternate-pipeline dependency pins
│   ├── embeddings.pkl            # Expected local normal gallery; ignored by Git
│   ├── criminal_embeddings.pkl  # Expected local criminal gallery; ignored by Git
│   └── face.db                   # Local SQLite database; ignored by Git
├── main.py                       # Older standalone webcam pipeline; not the Flask entry point
├── final_match.py                # Standalone webcam matching prototype
├── face_detect.py                # MTCNN face-detection helper for the root prototype
├── preprocess.py                 # Crop-resizing helper for the root prototype
├── matcher.py                    # Separate pickle-gallery matching utility
├── api/index.py                  # Vercel-oriented import wrapper with a fallback response
├── frontend/
│   ├── ARCHITECTURE.md           # Notes about the design/reference frontend
│   ├── DESIGN.md                 # Design-system notes
│   ├── code.html                 # Static design mockup, not served by Flask
│   └── screen.png                # Mockup/reference image, not a live-app screenshot
├── dataset/                      # Local input data, ignored by Git; may be absent after clone
├── detections/                   # Root-level local output from older scripts; ignored by Git
├── index.py                      # Health-only Flask entry point used by vercel.json
├── wsgi.py                       # WSGI import wrapper for backend.app
├── package.json                  # Convenience scripts; no Node-based frontend build
├── requirements.txt              # Root model-environment pins (macOS-oriented)
├── requirements-vercel.txt       # Minimal Flask/CORS pins; not the full ML runtime
├── vercel.json                   # Vercel configuration
├── .env.example                  # Placeholder environment-variable names
├── .gitignore                    # Excludes local datasets, embeddings, databases, and secrets
└── LICENSE                       # MIT License
```

**Data note:** `dataset/`, `detections/`, `*.pkl`, `*.db`, and `.env` are ignored by Git. Their presence in one developer's working copy does not mean they will be present in a fresh clone. Keep biometric samples and generated embeddings access-controlled, and only use data you are authorized to process.

## Installation and Setup

### Installation prerequisites

- Python **3.9.13**, as specified in `.python-version`.
- A virtual environment.
- A macOS-compatible TensorFlow environment for the exact root pins. The provided pinned dependencies include `tensorflow-macos`; Linux and Windows may need a different TensorFlow package set.
- A webcam connected to the machine running Flask if you want to use live monitoring.
- Prepared model galleries and database records for meaningful identity matching. They are not distributed by this repository.
- Internet access if you want external fonts/icons, Chart.js, or Supabase authentication.

### Clone the repository

```bash
git clone https://github.com/gargi-pandey/SENTINEL-AI.git
cd SENTINEL-AI
```

### Create and activate a virtual environment

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

### Install Python dependencies

The root `requirements.txt` contains the project's model-related pins. The Flask app also imports several packages that are not listed in that file, so install them explicitly:

```bash
python -m pip install -r requirements.txt
python -m pip install Flask flask-cors python-dotenv psutil
```

Supabase is optional. To use Supabase email/password or OAuth authentication, install its Python client as well:

```bash
python -m pip install supabase
```

The separate `backend/requirements.txt` has a different set of TensorFlow/NumPy pins and includes the `face_recognition` path. Do not blindly install both requirements files into the same environment; their pinned model dependencies differ. The primary Flask match path uses FaceNet and the pickle galleries, not `face_recognition`.

There is no separate frontend dependency-install or build step for the dashboard. Flask serves the Jinja templates and static JavaScript/CSS directly. The root `package.json` contains convenience scripts, not a Node frontend.

### Configure environment variables

No Supabase configuration is required just to start the local Flask server. For a safer local session key, create a root `.env` file and set:

```dotenv
FLASK_SECRET_KEY=replace_with_a_long_random_value
```

To enable Supabase Auth, also set the URL and anon/public key for your own Supabase project:

```dotenv
SUPABASE_URL=https://<your-project-ref>.supabase.co
SUPABASE_ANON_KEY=<your-supabase-anon-key>
```

The code also accepts `SUPABASE_KEY` in place of `SUPABASE_ANON_KEY`. Keep real values in `.env`, never commit them, and do not use a service-role key as the browser-facing anon key. `.env.example` includes `SUPABASE_SERVICE_ROLE_KEY`, but the current application does not read or use that variable.

If you copy `.env.example`, replace its placeholder values or remove the Supabase entries when not using Supabase. The local fallback in `auth.py` is for development only; it is not a real user database or production authentication mechanism.

### Prepare local profile data

The Flask app expects the two pickle galleries in `backend/`:

```text
backend/embeddings.pkl
backend/criminal_embeddings.pkl
```

The repository's `.gitignore` excludes these files, along with datasets and SQLite databases. You need to supply authorized face images and generate the artifacts locally. The scripts expect a dataset layout similar to:

```text
DATASET/
├── NORMAL/
│   └── person_name/
│       └── image.jpg
└── CRIMINAL/
    └── person_name/
        └── image.jpg
```

From `backend/`, the embedding generator reads `../DATASET/NORMAL` and `../DATASET/CRIMINAL`, and writes the pickle files in its current directory:

```bash
cd backend
python embeddings.py
```

`embeddings.py` uses MTCNN and FaceNet and keeps up to five face embeddings per person. The separate `populate_db.py` script uses `face_recognition` to populate SQLite `persons`/`embeddings` tables; the identity-list endpoints rely on the `persons` table. That script also expects the `DATASET/` path and `face_recognition` dependency.

> **Fresh-clone limitation:** the repository does not include these private/local artifacts. The app can start without the pickle galleries, but it will have no gallery matches. The web app creates the detections table when it starts; it does not automatically create/populate the separate `persons` table. The dataset folder names are uppercase in the scripts, while the `.gitignore` entry is lowercase `dataset/`; this can matter on case-sensitive filesystems.

### Start the backend

From the project root:

```bash
cd backend
python app.py
```

The Flask development server listens on port `5001`. Open:

- Sign-in page: <http://127.0.0.1:5001/auth/login>
- Dashboard: <http://127.0.0.1:5001/dashboard> (redirects to sign-in when no session exists)
- Health check: <http://127.0.0.1:5001/api/health>

The application is configured with Flask debug mode enabled and binds to all interfaces. Use it only for local development; do not expose this development server to an untrusted network.

### Optional npm convenience commands

The root `package.json` defines `npm run dev` and `npm start`, which invoke `../.venv/bin/python3 app.py` from `backend/`. They require a virtual environment at the repository root with that exact path. `npm run build` runs both database population and embedding generation and therefore requires the expected dataset directories and their dependencies; it is not a frontend build.

## Environment Variables

| Variable | Required? | Purpose |
| --- | --- | --- |
| `FLASK_SECRET_KEY` | Strongly recommended | Signs Flask session cookies. The code has an insecure development fallback when this is missing; set a unique random value before using the app beyond a disposable local demo. |
| `SUPABASE_URL` | Optional | Supabase project URL, read by `backend/auth.py`. |
| `SUPABASE_ANON_KEY` | Optional | Supabase public/anon key; used if `SUPABASE_KEY` is not set. |
| `SUPABASE_KEY` | Optional alternative | Alternate environment-variable name for the Supabase key. |
| `SUPABASE_SERVICE_ROLE_KEY` | Not used | Present as a placeholder in `.env.example`, but not read by the current application. Do not expose a service-role key in client-side code. |

Without a working Supabase configuration, the sign-in code can create a local development session. That fallback should not be mistaken for secure authentication. The optional Google/GitHub OAuth routes depend on a working Supabase project and provider configuration.

## Usage Guide

1. **Open the sign-in page.** Visit `http://127.0.0.1:5001/auth/login`. If Supabase is configured, use its configured sign-in flow. For local development without Supabase, the app has an offline-session fallback. Avoid OAuth buttons unless Supabase and the provider are configured and reachable.
2. **Open the dashboard.** After a session is established, the dashboard displays profile counts, detection history, and upload controls.
3. **Run an offline analysis.** Use **Browse Files** or drag a supported image/video into the upload area. The browser sends the file to `/api/upload`; the returned results are displayed in the upload/forensics views. Video processing may take longer because the server reads and samples frames.
4. **Review a match.** Select a row or profile result to open the profile modal. Compare the candidate and source manually; treat the label and score as a lead, not a conclusion.
5. **Use live monitoring if a host camera is available.** Select **Live Monitoring** and choose **Initialize Camera**. Grant camera access to the terminal/IDE process running Flask in macOS System Settings if prompted. The camera stream is from the Flask host, not from the browser device.
6. **Review analytics and settings.** The Analytics view shows hourly counts, a label breakdown, and repeat names. The theme toggle stores the chosen theme in the browser. The audio control enables or disables browser-generated alerts.
7. **Sign out when finished.** Use **Sign Out** in the sidebar to clear the local Flask session.

## HTTP API

The dashboard calls these Flask routes. Several APIs are not protected by the dashboard's login decorator; see [Limitations](#limitations) before exposing the service.

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | Redirects to the dashboard, or returns a small status payload when the `Accept` header is exactly `application/json`. |
| `GET` | `/dashboard` | Renders the dashboard; requires a Flask session. |
| `GET` | `/video_feed` | Streams camera frames as MJPEG. |
| `POST` | `/api/camera/start` | Attempts to open a camera connected to the server. |
| `POST` | `/api/camera/stop` | Releases the active camera. |
| `GET` | `/api/camera/status` | Returns whether the camera is active. |
| `GET` | `/api/stats` | Returns detection and loaded-gallery counts. |
| `GET` | `/detections` | Returns up to 50 non-false-positive detections. |
| `GET` | `/api/search` | Searches detections by `limit`, `label`, `name`, `date_from`, and `date_to` query parameters. |
| `POST` | `/api/upload` | Accepts a multipart form field named `file` and processes an image or video. |
| `GET` | `/api/person/<name>` | Returns a person summary, sightings, and saved-image names. |
| `GET` | `/api/person/<name>/sightings` | Returns stored sightings for a person. |
| `GET` | `/api/profile_image/<name>` | Searches the expected dataset folders for a registered source image. |
| `GET` | `/detections/<path:filename>` | Serves a saved detection crop. |
| `POST` | `/api/detection/<id>/false_positive` | Marks a detection as a false positive. |
| `GET` | `/api/analytics/timeline` | Counts detections grouped by hour. |
| `GET` | `/api/analytics/breakdown` | Counts detections grouped by label. |
| `GET` | `/api/analytics/repeat_offenders` | Lists names with more than one non-false-positive record. |
| `GET` | `/api/analytics/daily` | Returns detection counts grouped by date for up to 30 dates. |
| `GET` | `/api/health` | Returns uptime, camera, gallery, and session counters. |
| `GET` | `/api/criminal_db` | Lists criminal names from SQLite `persons` and adds JSON metadata. |
| `GET` | `/api/normal_db` | Lists normal names from SQLite `persons`. |
| `GET` / `POST` | `/auth/login` | Renders the auth page or submits email/password credentials. |
| `POST` | `/auth/signup` | Submits the account-creation form. |
| `GET` | `/auth/oauth/<provider>` | Starts configured Supabase OAuth for a provider such as Google or GitHub. |
| `POST` | `/auth/session` | Validates and stores a Supabase OAuth token in the Flask session. |
| `GET` | `/auth/logout` | Clears the Flask session. |

## Limitations

- **Similarity is not identity verification.** The app has no reported or validated accuracy measurements, demographic evaluation, or independent ground-truth process. The displayed score is a heuristic conversion, not a calibrated probability.
- **Thresholds are code-level heuristics.** The Flask app's `0.40` and `0.58` cosine-distance cutoffs are fixed in the route code. Other scripts use different thresholds and even different embedding libraries.
- **The web app uses basic liveness and mask heuristics.** Laplacian variance and a skin-color ratio are not dedicated, validated anti-spoof or mask models. The liveness helper treats an exception as live, which can fail open.
- **Uploaded video has reduced processing.** It samples about one frame per second, does not run the mask/liveness checks, and retains at most one result per detected name per video.
- **Biometric artifacts are external local state.** Pickle galleries, database files, face crops, and the dataset are gitignored. A fresh clone does not contain a ready-to-use identity gallery.
- **Two data stores serve different purposes.** The Flask matcher reads pickle galleries; profile-list APIs query SQLite `persons`; a separate module stores `face_recognition` vectors in SQLite. They are not synchronized automatically.
- **Some UI controls are incomplete.** The interface includes date/type/confidence filter controls and export-related buttons, but not every visible control is connected to a complete backend workflow. The false-positive API does not have a dashboard button.
- **Several dashboard views are unfinished.** Duplicate click handlers make the identity database navigation unreliable, and the forensics navigation does not consistently show its view. The threat-level card and decorative mini-bars are static UI elements, not live risk calculations.
- **Profiles cannot be enrolled in the dashboard.** The project has data-preparation scripts, but no web form or API for registering a new identity and reviewing its consent/provenance.
- **Stored flags are incomplete.** The detections table does not persist mask/liveness boolean values, so later polling can lose those distinctions.
- **The generated report contains misleading field labels.** The report calls the saved distance “Euclidean Dist.” even though the Flask matcher computes cosine distance.
- **Local file/database behavior is not production storage.** Uploads, crops, and SQLite records are local to the Flask host. There is no distributed queue, retention policy, multi-camera orchestration, or cloud object store.
- **Authentication is not production-ready.** Only the dashboard route uses `login_required`; API routes are generally callable without it. The offline fallback accepts a local session without verifying a real account, and the built-in Flask secret fallback is not secure.
- **Uploads and image routes need hardening before deployment.** The current app does not implement a production-grade upload size/type policy or a controlled evidence-retention process.
- **External assets need connectivity.** Google Fonts, Material Symbols, and Chart.js are fetched from CDNs.
- **Deployment configuration is not proof of a working deployment.** `vercel.json` points at the root `index.py`, which is a health-only Flask app. `requirements-vercel.txt` is a minimal Flask/CORS list and does not install the full model runtime. The configuration should not be read as a verified deployment of the face-recognition dashboard.
- **Platform portability is unverified.** The pinned requirements include macOS TensorFlow packages, and the root scripts expect uppercase `DATASET` folder names. Other operating systems may require dependency and path adjustments.

## Future Improvements

These are proposals, not features currently delivered by the web app:

- Replace the mask and liveness heuristics with validated models and report their tested limits.
- Calibrate thresholds using representative, consented datasets and publish evaluation methodology rather than implying scores are probabilities.
- Unify the FaceNet/pickle matcher and the `face_recognition`/SQLite pipeline behind one documented data model.
- Add a secure enrollment workflow with provenance, access controls, retention limits, and auditable corrections.
- Persist detection mask/liveness state and provide a human review flow for false positives.
- Protect all APIs, remove the offline authentication bypass for non-development use, and require a production session secret.
- Validate uploads, use safe generated file names, enforce size limits, and store evidence in a controlled location.
- Build a repeatable, cross-platform environment and automated test suite.
- Replace the health-only deployment entry point with a deployment design that supports the full model runtime and persistent data, then verify it before claiming deployment support.

## Contributing

Contributions are welcome, especially improvements that make the app safer, more testable, and clearer about uncertainty.

1. Open an issue describing the behavior or documentation change.
2. Create a focused branch and keep changes scoped to one concern.
3. Do not commit `.env`, personal biometric data, generated embeddings, SQLite databases, or detection images.
4. For matching or preprocessing changes, include a reproducible test and explain the dataset and evaluation limits. Never present a small sample as proof of general accuracy.
5. Run the relevant checks for the files you changed and manually verify the affected flow. The repository currently contains focused scripts under `backend/test_*.py`, but does not define one unified project test command or CI workflow.
6. Submit a pull request with a concise summary, test results, and any privacy/security implications.

## License

This project is distributed under the **MIT License**. See [LICENSE](./LICENSE) for the full text and its included copyright notice.
