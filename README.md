
# Gesture Camera Filter

A real-time interactive camera application that uses hand and facial
landmarks to control visual effects through natural gestures.

**Individual Project | GDGoC Yonsei ML/AI**

## Project Overview

Gesture Camera Filter explores Human-Computer Interaction (HCI)
through computer vision, allowing users to interact with a camera
application without traditional input devices.

The application uses OpenCV and MediaPipe Tasks API to track hand
and facial landmarks, recognize gestures, and apply interactive
visual effects in real time.

## Tech Stack

- Python
- OpenCV
- MediaPipe Tasks API
- Git / GitHub

## Features

| Mode | Description |
|---|---|
| Normal Mode | Switch between camera filters using hand gestures |
| Shape Mode | Apply visual effects to regions defined by hand gestures |
| Winter Mode | Interactive frost effects using mouth and fingertip tracking |

### Normal Mode

Control camera filters using predefined hand gestures.

| Gesture | Filter |
|---|---|
| Open Palm | Original Camera |
| Fist | Comic Filter |
| Peace Sign | Black and White |

A gesture must be held for 0.4 seconds before switching filters
to reduce unintended transitions.

### Shape Mode

- Two-hand landmark tracking
- Hand-based region selection
- Region-specific comic filter
- Shape boundary visualization
- Experimental shape recognition

### Winter Mode

An interactive camera experience inspired by a frosted window.

- Facial landmark and mouth-opening detection
- Interactive frost effects
- Fingertip-based interaction with the frost layer
- Frost reset functionality

### Interactive UI

- Fingertip-based interface interaction
- Switching between application modes
- Landmark visualization toggle
- Gesture recognition progress indicator
- Real-time mode and gesture status display

## System Architecture

```mermaid
flowchart TD
    A[Webcam Input] --> B[OpenCV Frame Processing]
    B --> C[MediaPipe Hand Tracking]
    C --> D[Landmark Extraction]
    D --> E[Interaction Controller]

    E --> F[Normal Mode]
    E --> G[Shape Mode]
    E --> H[Winter Mode]

    B --> I[Face Tracking in Winter Mode]
    I --> H

    F --> J[Gesture-based Filters]
    G --> K[Region-based Filters]
    H --> L[Interactive Frost Effects]

    J --> M[UI and Visualization]
    K --> M
    L --> M

    M --> N[Real-time Camera Output]
```

## Project Structure

```text
gesture-camera-filter/
├── experiments/
│   ├── 1_webcam.py
│   ├── 2_handtrack.py
│   ├── 3_simplegesturefilter.py
│   ├── 4_triangle.py
│   └── 5_trianglefilter.py
│
├── product/
│   ├── main.py
│   ├── hand_tracking.py
│   ├── face_tracking.py
│   ├── gestures.py
│   ├── filters.py
│   ├── ui.py
│   ├── shape_mode.py
│   └── winter_mode.py
│
├── hand_landmarker.task
├── face_landmarker.task
├── requirements.txt
├── .gitignore
└── README.md
```

### Core Modules

| Module | Responsibility |
|---|---|
| main.py | Application entry point and main processing loop |
| hand_tracking.py | Hand landmark and fingertip tracking |
| face_tracking.py | Facial landmarks and mouth detection |
| gestures.py | Landmark-based gesture classification |
| filters.py | Image processing and visual filters |
| ui.py | Interactive UI and mode management |
| shape_mode.py | Hand-based region selection and filtering |
| winter_mode.py | Interactive frost effects |

The `experiments/` directory contains incremental prototypes
developed during the earlier stages of the project.

The `product/` directory contains the integrated, modular application.

## Installation

Clone the repository:

```bash
git clone https://github.com/csumin0712/gesture-camera-filter.git
cd gesture-camera-filter
```

Create a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The required MediaPipe model files are included in the repository.

## How to Run

From the root directory:

```bash
python product/main.py
```

Allow webcam access when prompted.

Press `Q` or `Esc` to exit the application.

## Technical Decisions

### Gesture Stability

A gesture-hold mechanism requires users to maintain a gesture
for 0.4 seconds before changing filters.

This is designed to reduce unintended filter switching caused
by temporary or unstable gesture recognition.

### Conditional Face Tracking

Facial landmark detection is performed only in Winter Mode,
where facial information is required.

### Processing Frequency

Face tracking is performed every two frames instead of every
frame to reduce unnecessary computation during real-time
video processing.

### Modular Architecture

Hand tracking, face tracking, gesture recognition, image
processing, and UI management are separated into individual
modules to improve maintainability and extensibility.

## Development Progress

### Stage 1 — Real-time Video Processing

- Webcam capture
- Camera mirroring
- Basic image filters
- Clock display

### Stage 2 — Hand Tracking

- MediaPipe Hand Landmarker integration
- One-hand and two-hand tracking
- Fingertip tracking
- Landmark visualization

### Stage 3 — Gesture Recognition

- Landmark-based gesture classification
- Gesture-controlled filter switching
- Interactive camera controls

### Stage 4 — Shape Recognition

- Two-hand gesture experiments
- Region-based image filtering
- Shape boundary visualization

### Stage 5 — Integrated Application

- Modular application structure
- Multiple interaction modes
- Face landmark tracking
- Winter Mode
- Interactive UI
- Gesture stability improvements
- Conditional face tracking

## Future Improvements

- Improve gesture recognition across different hand orientations
- Improve the stability of two-hand shape recognition
- Expand supported gestures and visual effects
- Improve interactive UI responsiveness
- Benchmark FPS and processing latency
- Further optimize real-time video processing

## Learning Outcomes

- Computer vision and real-time video processing
- Hand and facial landmark-based interaction
- Rule-based gesture classification
- Human-Computer Interaction (HCI)
- Modular software development
- Rapid prototyping and iterative development
- Performance-aware application design
- Project improvement through peer feedback

## Acknowledgements

Developed as an individual project through the GDGoC Yonsei
ML/AI community.
