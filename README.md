<div align="center">

# 🧠 NeuroLens: AI Attention & Drowsiness Detection System v2.0

**A production-grade, privacy-first computer vision system for real-time cognitive state monitoring.**

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg?logo=opencv)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-00ADD8.svg?logo=google)](https://developers.google.com/mediapipe)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg?logo=streamlit)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker)](https://www.docker.com/)

[**Features**](#-features) • [**Architecture**](#-architecture) • [**Installation**](#-installation) • [**Usage**](#-usage) • [**API Reference**](#-api-reference) • [**Contributing**](#-contributing)

</div>

---

## 📖 Overview

The **AI Attention & Drowsiness Detection System v2.0** is an advanced machine-learning powered application that analyzes user behavior in real-time. Utilizing state-of-the-art facial landmark detection and pose estimation, it continuously tracks visual focus, detects fatigue symptoms, recognizes emotional states, and monitors mobile phone usage. 

Unlike cloud-based solutions, this system performs **100% local inference**—ensuring zero latency and absolute data privacy. It generates a comprehensive **Productivity Score** grading your session and provides actionable, personalized feedback.

---

## ✨ Features

### 1. Advanced Computer Vision Core
- **Micro-Sleep & Drowsiness Detection:** Calculates dynamic Eye Aspect Ratios (EAR) with high-precision blink counting. Triggers immediate alerts if eyes remain shut beyond safe thresholds.
- **Attention & Gaze Tracking:** Uses algorithmic head pose estimation (Yaw/Pitch/Roll via `solvePnP`) to determine exactly where the user is looking.
- **Phone Usage Detection:** Leverages MediaPipe Hands to detect sustained mobile phone use (configurable threshold, default 4s+) to discourage workflow interruptions.
- **Real-Time Emotion Recognition:** Classifies 6 complex emotional states (Happy, Sad, Surprised, Confused, Stressed, Neutral) using facial geometry ratios.

### 2. Intelligent Scoring & Analytics
- **Holistic Productivity Score:** An algorithmically weighted 0-100 metric (Attention 30%, Focus 25%, Drowsiness Penalty 20%, Phone Penalty 15%, Blink Health 10%) mapped to an A+ to F grading scale.
- **Adaptive Auto-Calibration:** Learns the user's facial baseline in the first 3 seconds of initialization to ensure high accuracy across diverse eye shapes and lighting conditions.
- **Multi-Person Tracking:** Capable of multiplexing up to 4 parallel faces simultaneously in group settings.

### 3. Comprehensive Alerting Subsystems
- **Text-to-Speech (TTS) Voice Commands:** Context-aware spoken warnings (e.g., *"Wake up! You seem drowsy."*) via `pyttsx3`.
- **Acoustic feedback:** Configurable frequency-based beep alerts with built-in cooldowns to prevent alarm fatigue.
- **Automated SMTP Reporting:** Delivers formatted session summary emails directly to your inbox using a secure background thread.

### 4. Enterprise-Grade Tooling
- **Streamlit Web Dashboard:** Interactive analytics UI featuring live tracking feeds, historical time-series charts, and aggregate metrics.
- **FastAPI REST Interop:** Lightweight HTTP endpoints for extending the platform into third-party ecosystem tools (e.g., Slack integrations, external dashboards).
- **Integrated Pomodoro Timer:** Seamlessly fuses the 25/5 Pomodoro technique with the CV detection core for guided focus sprints.

---

## 🏗️ Architecture

```mermaid
graph TD
    A[Webcam Feed] --> B(MediaPipe Face Mesh)
    A --> C(MediaPipe Hands)
    
    B --> D[Eye Aspect Ratio / EAR]
    B --> E[Head Pose Estimation]
    B --> F[Facial Geometry]
    
    C --> G[Phone Usage Detection]
    
    D --> H(Drowsiness & Blink Tracking)
    E --> I(Attention Vector)
    F --> J(Emotion Classifier)
    
    H --> K{Scoring Engine}
    I --> K
    J --> K
    G --> K
    
    K --> L[Persistent SQLite DB]
    K --> M[Visual & Audio Alerts]
    K --> N[Session Reports / CSV]
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- Webcam (built-in or USB)
- Docker (optional, for containerized deployment)

### Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/ai-attention-monitor.git
   cd ai-attention-monitor
   ```

2. **Create a virtual environment (Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Docker Deployment

To launch the web dashboard and REST API without tampering with local environments:

```bash
docker-compose up -d --build
```
*Note: Docker cannot easily access host webcams on macOS/Windows without passthrough configurations. Use Docker primarily for the API and Dashboard components.*

---

## 🛠️ Usage

### 1. Desktop Application (OpenCV UI)

Fire up the core detection engine natively:
```bash
python main.py
```

**CLI Argument Overrides:**
| Flag | Effect |
|------|--------|
| `--no-voice` | Mute pyttsx3 Text-to-Speech alerts |
| `--no-record` | Disable writing the session output to a local `.mp4` |
| `--no-calibration` | Skip the 3-second baseline facial calibration |
| `--max-faces <int>` | Set the upper limit for concurrent tracked subjects (default: 1) |
| `--no-email` | Bypasses the SMTP post-session notification |

**In-App Keyboard Bindings:**
- `q` : Safely terminate session, save logs, and compile report.
- `s` : Toggle acoustic beep alerts on/off.
- `v` : Toggle Text-to-Speech voice warnings on/off.
- `r` : Hard refresh current session statistics.

### 2. Analytics Dashboard (Streamlit)

Access the live metrics and historical data via the browser:
```bash
streamlit run dashboard.py
```
Navigate to `http://localhost:8501`. Features include:
- **Live Detection Room:** Real-time data streams and webcam overlays.
- **Session History:** In-depth reviews and dynamic charts of your past performance.
- **Pomodoro Timer:** Launch strictly timed focus sessions.

### 3. REST API (FastAPI)

Boot the backend server for programmable access:
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Swagger UI documentation will be instantly available at `http://localhost:8000/docs`.

---

## 🧮 Productivity Grading Paradigm

The system maps your raw cognitive and behavioral data into an intuitive letter-grade standard:

| Score Bracket | Grade | Interpretation |
|---------------|-------|----------------|
| **95 - 100** | A+ | Exemplary focus. State of flow achieved. |
| **90 - 94** | A | Highly productive. |
| **85 - 89** | A- | Very good, minor distractions. |
| **80 - 84** | B+ | Good baseline attention. |
| **70 - 79** | B / B- | Average. Easily distracted but functional. |
| **60 - 69** | C+ / C | Needs improvement. High phone usage/fatigue. |
| **40 - 59** | D+ / D | Poor. Severe drowsiness or disengagement. |
| **0 - 39** | F | Failing. Rest or take a break immediately. |

---

## 🔧 Configuration Environment Variables

To enable automated email reports, define the following variables in a `.env` file or export them to your shell:

```env
ALERT_EMAIL_FROM="your-email@gmail.com"
ALERT_EMAIL_PASSWORD="your-app-password" # Use App Passwords, not account passwords
ALERT_EMAIL_TO="manager-or-self@example.com"
ALERT_SMTP_SERVER="smtp.gmail.com"       # Default: smtp.gmail.com
ALERT_SMTP_PORT="587"                    # Default: 587
```

---

## 📁 Repository Structure

```text
├── main.py                  # Primary OpenCV desktop entrypoint
├── dashboard.py             # Streamlit application UI
├── api.py                   # FastAPI application
├── requirements.txt         # Pip dependency map
├── Dockerfile               # Environment definition
├── docker-compose.yml       # Service orchestration
│
├── core_data/               # Auto-generated on first run
│   ├── sessions.db          # SQLite persistent storage
│   └── reports/             # Output folder for CSV/TXT artifacts
│
├── detection/               # Core execution pipelines
│   └── detector.py          # Unified MediaPipe overlay logic
│
├── utils/                   # Shared modular libraries
│   ├── ear.py               # Eye Aspect Ratio algorithm
│   ├── head_pose.py         # solvePnP attention math
│   ├── phone_detector.py    # Hand landmark heuristics
│   ├── emotion.py           # Emotional geometry parser
│   ├── productivity.py      # Grade calculation logic
│   ├── alerts.py            # Audio/Visual signal manager
│   ├── notifications.py     # Background SMTP queue
│   └── pomodoro.py          # Integrated timer state machine
│
└── analytics/               # Data marshaling and visualization
    ├── tracker.py           # In-memory session aggregator
    ├── database.py          # SQLite ORM/wrappers
    └── report.py            # PDF/TXT/CSV report builders
```

---

## 🐛 Troubleshooting & FAQ

**Q: The webcam isn't initializing?**  
> *Ensure no other application (Zoom, OBS) is hard-locking the camera interface. Check standard OS privacy permissions.*

**Q: MediaPipe inference is sluggish on my machine?**  
> *If you lack a dedicated GPU, standard CPU inference might bottleneck. Try passing the `--max-faces 1` flag to reduce the matrix overhead.*

**Q: Text-to-Speech (voice alerts) triggers a crash?**  
> *Ensure system-level dependencies for `pyttsx3` are installed. For Linux it requires `espeak` (`sudo apt install espeak`).*

---

## 🤝 Contributing

We welcome pull requests and issues from the community! 

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

<div align="center">
<b>Engineered for focus. Built with Python, OpenCV, and MediaPipe.</b>
</div>
