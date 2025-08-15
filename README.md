# AthleteRise Cricket Cover Drive Analysis

This repository contains a Streamlit-based application for analyzing cricket cover drive techniques using video input. The app processes uploaded videos, extracts biomechanical metrics, detects phases of the shot, identifies the cricket bat, and provides an evaluation with downloadable results.

## Project Overview

The application leverages MediaPipe for pose estimation and OpenCV for video processing to analyze a cricketer's cover drive. It provides real-time feedback on key biomechanical metrics, segments the shot into phases, detects the bat, and generates a detailed evaluation. The solution is designed as part of the AthleteRise assignment and includes bonus features for enhanced analysis.

## Features

### Core Functionality
- **Video Upload**: Upload MP4 or AVI video files containing a cover drive shot.
- **Pose Estimation**: Uses MediaPipe to detect and track body keypoints (e.g., shoulders, elbows, hips, knees, ankles).
- **Biomechanical Metrics**: Calculates and displays:
  - Elbow angle
  - Spine lean
  - Head-over-knee distance
  - Foot angle
- **Evaluation**: Provides scores and feedback for:
  - Footwork
  - Head position
  - Swing control
  - Balance
  - Follow-through
- **Output**:
  - Annotated video with overlays showing metrics and feedback.
  - JSON file with detailed evaluation scores.
  - Download options for both annotated video and evaluation.

### Bonus Features
- **Phase Segmentation**: Identifies key phases of the cover drive:
  - Stance
  - Backlift
  - Contact
  - Follow-through
  - Based on elbow angle and spine lean thresholds.
- **Bat Detection**: Detects the cricket bat using contour-based methods and calculates its angle relative to the wrist and elbow. Includes a "bat_technique" score in the evaluation.

## Requirements

- **Python 3.7+**
- **Dependencies**:
  - `streamlit`
  - `opencv-python`
  - `mediapipe`
  - `numpy`
  - `matplotlib`
  - `yt-dlp` (optional, for potential future video download features)

Install dependencies using:
```bash
pip install -r requirements.txt

Usage

Run the Streamlit app:
bashstreamlit run app.py

Open your web browser and navigate to the provided local URL (e.g., http://localhost:8501).
Upload a video file (MP4 or AVI) showing a cover drive shot.
Wait for processing to complete. The app will:

Display the annotated video with metrics, phases, and bat angle.
Show the evaluation scores in JSON format.
Offer download links for the annotated video and evaluation JSON.



File Structure

app.py: Main Streamlit application script containing all logic for video processing, metric calculation, phase segmentation, bat detection, and UI.
output/: Directory for saving processed video (annotated_video.mp4) and evaluation (evaluation.json).
README.md: This file.

Configuration

Thresholds: Adjustable constants in app.py (e.g., GOOD_ELBOW_ANGLE, GOOD_FOOT_ANGLE) can be tuned based on coaching norms or specific requirements.
Resolution: Videos are downscaled to 640x480 for performance; modify RESOLUTION in app.py if needed.
Leg Preference: Set USE_RIGHT_LEG to True if analyzing a left-handed batsman.

Known Limitations

Phase Segmentation: Current logic uses simple thresholds and may need refinement (e.g., velocity analysis or machine learning) for accuracy.
Bat Detection: Relies on contour detection with a white color threshold; may fail with different bat colors or complex backgrounds. Consider using a pre-trained model (e.g., YOLO) for robustness.
Performance: Processing long videos may be slow; optimize by reducing frame rate or using GPU acceleration.

Future Improvements

Integrate machine learning for more accurate phase segmentation and bat detection.
Add interactive UI elements (e.g., sliders for threshold adjustments).
Support additional shot types beyond the cover drive.

Contributing
Feel free to fork this repository, submit issues, or send pull requests for improvements. Contributions to enhance accuracy, performance, or UI are welcome!