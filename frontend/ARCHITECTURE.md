# Sentinel AI — Frontend Architecture

## Directory Structure

```
FACE_RECOGNITION_PROJECT/
├── frontend/                    # Design reference & documentation
│   ├── DESIGN.md               # Design system documentation
│   ├── ARCHITECTURE.md         # This file
│   ├── code.html               # Original design mockup (reference only)
│   └── screen.png              # Design screenshot reference
│
├── templates/                   # Flask Jinja2 templates (served by app.py)
│   └── index.html              # Main application template
│
├── static/                      # Static assets served by Flask
│   ├── css/
│   │   └── style.css           # Design system stylesheet (all styles)
│   └── js/
│       └── main.js             # Application logic (navigation, API, rendering)
│
├── app.py                       # Flask web server (serves frontend + API)
└── main.py                      # Standalone OpenCV detection (no web UI)
```

## How It Works

1. **`app.py`** is the Flask server that:
   - Serves `templates/index.html` at `/`
   - Streams camera feed at `/video_feed`
   - Provides REST APIs (`/api/stats`, `/detections`, `/api/criminal_db`, `/api/normal_db`)

2. **`templates/index.html`** is the single-page dashboard that:
   - Uses `static/css/style.css` for all styling (BEM methodology)
   - Uses `static/js/main.js` for all interactivity
   - Loads Google Fonts (Inter) and Material Symbols Outlined icons via CDN

3. **`static/css/style.css`** implements the Sovereign Interface design system:
   - CSS custom properties for all design tokens
   - Component-based styles using BEM naming
   - Responsive breakpoints
   - Micro-animations for live detection items

4. **`static/js/main.js`** handles:
   - Navigation between Dashboard / Criminal DB / Normal DB / Live Monitoring
   - Real-time polling of `/api/stats` and `/detections` every 2 seconds
   - Dynamic rendering of the live analysis panel and detections table
   - Search/filter functionality

## Running the Server

```bash
cd FACE_RECOGNITION_PROJECT
source .venv/bin/activate  # or: source venv/bin/activate
python app.py
```

Then open **http://localhost:5001** in your browser.

## Design Tokens

All colors, spacing, typography, and shadows are defined as CSS custom properties in `style.css`.
See `frontend/DESIGN.md` for the full design philosophy and guidelines.
