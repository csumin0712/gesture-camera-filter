
# Gesture Camera Filter

A real-time interactive camera application that uses computer
vision to recognize hand gestures and control visual filters
without physical input devices.

**Individual Project | GDGoC Yonsei ML/AI**

## Project Overview

This project explores an alternative approach to human-computer
interaction (HCI) by using hand gestures as user input.

With OpenCV and MediaPipe, the application tracks hand landmarks
in real time, recognizes gestures, and applies corresponding
visual effects to the webcam feed.

## Tech Stack

- Python
- OpenCV
- MediaPipe Tasks API
- Git / GitHub

## Features

- Real-time webcam processing
- One-hand and two-hand landmark tracking
- Hand gesture classification
- Gesture-based camera filter switching
- Interactive visual effects
- Two-hand shape recognition (under development)
- Region-based image filtering (under development)

## Gesture Controls

| Gesture | Effect |
|---|---|
| Open Palm | Original Camera |
| Fist | Comic Filter |
| Peace Sign | Black and White |
| Two-hand Triangle | Region-based Filter (Experimental) |

## System Architecture

```mermaid
flowchart TD
    A[Webcam Input] --> B[OpenCV Frame Processing]
    B --> C[MediaPipe Hand Tracking]
    C --> D[Landmark Extraction]
    D --> E[Gesture Classification]
    E --> F[Filter Selection]
    F --> G[Real-time Output]
```

## Project Structure

```text
gesture-camera-filter/
├── 1_webcam.py
├── 2_handtrack.py
├── 3_simplegesturefilter.py
├── product/
│   ├── main.py
│   ├── hand_tracking.py
│   ├── gestures.py
│   ├── filters.py
│   ├── ui.py
│   └── shape_mode.py
├── hand_landmarker.task
├── requirements.txt
└── README.md
```

The initial Python scripts document the development process.
The product directory contains the modular implementation.

## Installation

Clone the repository:

```bash
git clone https://github.com/csumin0712/gesture-camera-filter.git
cd gesture-camera-filter
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python product/main.py
```

Allow camera access when prompted.

## Development Progress

### Stage 1 — Real-time Video Processing

- Webcam capture using OpenCV
- Camera mirroring
- Basic image filters
- Clock display

### Stage 2 — Computer Vision

- MediaPipe Hand Landmarker integration
- One-hand and two-hand tracking
- Hand landmark and fingertip tracking

### Stage 3 — Gesture Recognition

- Landmark-based gesture classification
- Gesture-based filter switching
- Interactive camera control

### Stage 4 — Modular Development

- Separation of hand tracking, gesture recognition,
  image processing, and UI components
- Two-hand shape recognition experiments
- Region-based filter development

## Technical Challenges

- Improving gesture recognition stability
- Handling different hand positions and orientations
- Maintaining responsive real-time interaction
- Reducing incorrect gesture detection
- Designing intuitive gesture-based controls

## Future Improvements

- More robust two-hand shape recognition
- Face-specific visual filters
- Additional gesture-based effects
- Hover-based interactive controls
- Finger drawing and erasing
- Performance optimization
- Improved user interface

## What I Learned

- Applying computer vision to interactive applications
- Processing real-time visual data
- Designing landmark-based classification logic
- Modular software development
- Iterative prototyping and debugging
- Improving features through peer feedback

## Acknowledgements

Developed as an individual project through the GDGoC Yonsei
ML/AI community.
