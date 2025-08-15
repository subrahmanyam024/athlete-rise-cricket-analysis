import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import os
import json
import yt_dlp
from math import atan2, degrees
import time
import matplotlib.pyplot as plt
import tempfile

# Constants
OUTPUT_VIDEO_PATH = "output/annotated_video.mp4"
EVALUATION_PATH = "output/evaluation.json"
SMOOTHNESS_PLOT_PATH = "output/smoothness_plot.png"
TARGET_FPS = 30  # Normalize to this if needed
RESOLUTION = (640, 480)  # Downscale for speed
USE_RIGHT_LEG = False  # Set to True if left leg detection fails

# Thresholds
GOOD_ELBOW_ANGLE = (100, 140)  # degrees
GOOD_SPINE_LEAN = (-10, 10)    # degrees from vertical
GOOD_HEAD_KNEE_DIST = 50       # pixels
GOOD_FOOT_ANGLE = (-45, 110)   # degrees
BAT_CONTACT_ANGLE = (30, 60)   # degrees (example range for bat angle at contact)

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False, min_detection_confidence=0.3)

def get_keypoints(frame):
    """Extract keypoints from a frame using MediaPipe."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        keypoints = {
            'head': landmarks[mp_pose.PoseLandmark.NOSE],
            'left_shoulder': landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER],
            'right_shoulder': landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER],
            'left_elbow': landmarks[mp_pose.PoseLandmark.LEFT_ELBOW],
            'right_elbow': landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW],
            'left_wrist': landmarks[mp_pose.PoseLandmark.LEFT_WRIST],
            'right_wrist': landmarks[mp_pose.PoseLandmark.RIGHT_WRIST],
            'left_hip': landmarks[mp_pose.PoseLandmark.LEFT_HIP],
            'right_hip': landmarks[mp_pose.PoseLandmark.RIGHT_HIP],
            'left_knee': landmarks[mp_pose.PoseLandmark.LEFT_KNEE],
            'right_knee': landmarks[mp_pose.PoseLandmark.RIGHT_KNEE],
            'left_ankle': landmarks[mp_pose.PoseLandmark.LEFT_ANKLE],
            'right_ankle': landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE],
        }
        for key, lm in keypoints.items():
            if lm.visibility < 0.5:
                keypoints[key] = None
        return keypoints, results.pose_landmarks
    return None, None

def calculate_angle(p1, p2, p3):
    """Calculate angle between three points."""
    if None in (p1, p2, p3):
        return None
    x1, y1 = (p1.x, p1.y) if hasattr(p1, 'x') else (p1['x'], p1['y'])
    x2, y2 = (p2.x, p2.y) if hasattr(p2, 'x') else (p2['x'], p2['y'])
    x3, y3 = (p3.x, p3.y) if hasattr(p3, 'x') else (p3['x'], p3['y'])
    v1 = np.array([x1 - x2, y1 - y2])
    v2 = np.array([x3 - x2, y3 - y2])
    dot = np.dot(v1, v2)
    det = np.linalg.norm(v1) * np.linalg.norm(v2)
    return degrees(np.arccos(dot / det)) if det != 0 else None

def detect_bat(frame, keypoints):
    """Detect bat using contour detection (simplified)."""
    if frame is None or frame.size == 0:
        return None
    # Convert to HSV for better edge detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Simple threshold (adjust based on bat color, e.g., white or black)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    mask = cv2.inRange(hsv, lower_white, upper_white)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 100:  # Minimum area threshold
            x, y, w, h = cv2.boundingRect(largest_contour)
            # Assume bat is aligned with wrist to elbow for angle
            wrist = keypoints['right_wrist'] if keypoints['right_wrist'] else keypoints['left_wrist']
            elbow = keypoints['right_elbow'] if keypoints['right_elbow'] else keypoints['left_elbow']
            if wrist and elbow:
                bat_angle = calculate_angle({'x': x/w, 'y': y/h}, wrist, elbow)
                return {'x': x/w, 'y': y/h, 'angle': bat_angle}
    return None

def get_metrics(keypoints, prev_metrics=None, frame_count=0, frame=None):
    """Compute biomechanical metrics and detect phases."""
    metrics = {}
    
    # Elbow angle
    metrics['elbow_angle'] = calculate_angle(
        keypoints['right_shoulder'], keypoints['right_elbow'], keypoints['right_wrist']
    )
    
    # Spine lean
    if all(k is not None for k in [keypoints['left_hip'], keypoints['right_hip']]):
        mid_hip = np.array([(keypoints['left_hip'].x + keypoints['right_hip'].x) / 2,
                           (keypoints['left_hip'].y + keypoints['right_hip'].y) / 2])
    else:
        mid_hip = None
    if all(k is not None for k in [keypoints['left_shoulder'], keypoints['right_shoulder']]):
        mid_shoulder = np.array([(keypoints['left_shoulder'].x + keypoints['right_shoulder'].x) / 2,
                                (keypoints['left_shoulder'].y + keypoints['right_shoulder'].y) / 2])
    else:
        mid_shoulder = None
    
    if mid_hip is not None and mid_shoulder is not None:
        spine_vector = [mid_shoulder[0] - mid_hip[0], mid_shoulder[1] - mid_hip[1]]
        vertical = [0, -1]
        metrics['spine_lean'] = degrees(atan2(spine_vector[1], spine_vector[0]) - atan2(vertical[1], vertical[0]))
    else:
        metrics['spine_lean'] = None
    
    # Head-over-knee distance
    front_knee = 'right_knee' if USE_RIGHT_LEG else 'left_knee'
    if keypoints['head'] and keypoints[front_knee]:
        metrics['head_knee_dist'] = abs(keypoints['head'].x - keypoints[front_knee].x) * RESOLUTION[0]
    else:
        metrics['head_knee_dist'] = prev_metrics['head_knee_dist'] if prev_metrics else None
    
    # Foot angle
    front_ankle = 'right_ankle' if USE_RIGHT_LEG else 'left_ankle'
    front_knee = 'right_knee' if USE_RIGHT_LEG else 'left_knee'
    if keypoints[front_ankle] and keypoints[front_knee]:
        ref_point = {'x': keypoints[front_knee].x + 1, 'y': keypoints[front_knee].y}
        metrics['foot_angle'] = calculate_angle(keypoints[front_ankle], keypoints[front_knee], ref_point)
    else:
        metrics['foot_angle'] = prev_metrics['foot_angle'] if prev_metrics else None
    
    # Phase detection (simplified)
    if metrics['elbow_angle'] is not None and metrics['elbow_angle'] < 90:
        metrics['phase'] = 'Stance'
    elif metrics['elbow_angle'] is not None and 90 <= metrics['elbow_angle'] < 120:
        metrics['phase'] = 'Backlift'
    elif metrics['spine_lean'] is not None and abs(metrics['spine_lean']) < 5:
        metrics['phase'] = 'Contact'
    else:
        metrics['phase'] = 'Follow-through'
    
    # Bat detection
    metrics['bat'] = detect_bat(frame, keypoints) if frame is not None else None
    
    if metrics['foot_angle'] is not None:
        print(f"Frame {frame_count}: foot_angle = {metrics['foot_angle']:.1f}°")
    
    return metrics

def generate_evaluation(metrics_history):
    """Generate evaluation with phase and bat feedback."""
    evaluation = {
        'footwork': {'score': 0, 'feedback': []},
        'head_position': {'score': 0, 'feedback': []},
        'swing_control': {'score': 0, 'feedback': []},
        'balance': {'score': 0, 'feedback': []},
        'follow_through': {'score': 0, 'feedback': []},
        'bat_technique': {'score': 0, 'feedback': []}
    }
    
    valid_metrics = [m for m in metrics_history if any(v is not None for v in m.values())]
    if not valid_metrics:
        evaluation['footwork']['feedback'] = ["No detections; check video angle"]
        return evaluation
    
    # Footwork
    foot_angles = [m['foot_angle'] for m in valid_metrics if m['foot_angle'] is not None]
    if foot_angles:
        valid_count = sum(GOOD_FOOT_ANGLE[0] <= a <= GOOD_FOOT_ANGLE[1] for a in foot_angles)
        total_count = len(foot_angles)
        foot_score = min(10, int(10 * max(0, valid_count - 0.5 * total_count) / (0.5 * total_count))) if total_count > 0 else 0
        evaluation['footwork']['score'] = foot_score
        evaluation['footwork']['feedback'] = ["Good foot direction"] if foot_score >= 7 else ["Adjust foot angle"]
    
    # Head position
    head_dists = [m['head_knee_dist'] for m in valid_metrics if m['head_knee_dist'] is not None]
    if head_dists:
        head_score = min(10, int(10 * sum(d <= GOOD_HEAD_KNEE_DIST for d in head_dists) / len(head_dists)))
        evaluation['head_position']['score'] = head_score
        evaluation['head_position']['feedback'] = ["Head well-aligned"] if head_score >= 7 else ["Keep head over knee"]
    
    # Balance
    spine_leans = [m['spine_lean'] for m in valid_metrics if m['spine_lean'] is not None]
    if spine_leans:
        balance_score = min(10, int(10 * sum(GOOD_SPINE_LEAN[0] <= s <= GOOD_SPINE_LEAN[1] for s in spine_leans) / len(spine_leans)))
        evaluation['balance']['score'] = balance_score
        evaluation['balance']['feedback'] = ["Stable balance"] if balance_score >= 7 else ["Maintain upright spine"]
    
    # Swing control and follow-through
    elbow_angles = [m['elbow_angle'] for m in valid_metrics if m['elbow_angle'] is not None]
    if elbow_angles:
        swing_score = min(10, int(10 * sum(GOOD_ELBOW_ANGLE[0] <= e <= GOOD_ELBOW_ANGLE[1] for e in elbow_angles) / len(elbow_angles)))
        evaluation['swing_control']['score'] = swing_score
        evaluation['swing_control']['feedback'] = ["Smooth swing"] if swing_score >= 7 else ["Control elbow angle"]
        evaluation['follow_through']['score'] = swing_score
        evaluation['follow_through']['feedback'] = ["Good follow-through"] if swing_score >= 7 else ["Extend follow-through"]
    
    # Bat technique
    bat_angles = [m['bat']['angle'] for m in valid_metrics if m['bat'] and m['bat']['angle'] is not None]
    if bat_angles:
        contact_count = sum(BAT_CONTACT_ANGLE[0] <= a <= BAT_CONTACT_ANGLE[1] for a in bat_angles)
        bat_score = min(10, int(10 * contact_count / len(bat_angles)))
        evaluation['bat_technique']['score'] = bat_score
        evaluation['bat_technique']['feedback'] = ["Good bat angle"] if bat_score >= 7 else ["Adjust bat angle at contact"]
    
    return evaluation

def plot_smoothness(metrics_history, output_path="output/smoothness_plot.png"):
    """Plot elbow angle and spine lean over time."""
    times = [i / TARGET_FPS for i in range(len(metrics_history))]
    elbow_angles = [m['elbow_angle'] for m in metrics_history if m.get('elbow_angle') is not None]
    spine_leans = [m['spine_lean'] for m in metrics_history if m.get('spine_lean') is not None]
    
    plt.figure(figsize=(10, 6))
    if elbow_angles:
        plt.plot(times[:len(elbow_angles)], elbow_angles, label='Elbow Angle (°)', color='blue')
    if spine_leans:
        plt.plot(times[:len(spine_leans)], spine_leans, label='Spine Lean (°)', color='orange')
    
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (°)')
    plt.title('Elbow Angle and Spine Lean Smoothness')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()
    print(f"Smoothness plot saved to {output_path}")

def process_video(video_path):
    """Process the uploaded video and return outputs."""
    os.makedirs("output", exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Error opening video file")
        return None, None
    
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    fourcc = cv2.VideoWriter_fourcc(*'H264')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, RESOLUTION)
    
    frame_count = 0
    metrics_history = []
    prev_metrics = None
    start_time = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.resize(frame, RESOLUTION)
        keypoints, landmarks = get_keypoints(frame)
        front_ankle = 'right_ankle' if USE_RIGHT_LEG else 'left_ankle'
        front_knee = 'right_knee' if USE_RIGHT_LEG else 'left_knee'
        print("Landmarks:", bool(landmarks), "Front ankle:", bool(keypoints[front_ankle] if keypoints else False), "Front knee:", bool(keypoints[front_knee] if keypoints else False))
        metrics = get_metrics(keypoints, prev_metrics, frame_count, frame) if keypoints else {}
        metrics_history.append(metrics)
        prev_metrics = metrics.copy() if metrics else prev_metrics
        
        if landmarks:
            mp_drawing.draw_landmarks(frame, landmarks, mp_pose.POSE_CONNECTIONS)
        
        y_pos = 30
        for key, value in metrics.items():
            if value is not None and key != 'phase' and key != 'bat':
                text = f"{key}: {value:.1f}{'°' if 'angle' in key else ' px'}"
                cv2.putText(frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_pos += 30
                if key == 'elbow_angle' and GOOD_ELBOW_ANGLE[0] <= value <= GOOD_ELBOW_ANGLE[1]:
                    cv2.putText(frame, "✅ Good elbow", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                elif key == 'spine_lean' and GOOD_SPINE_LEAN[0] <= value <= GOOD_SPINE_LEAN[1]:
                    cv2.putText(frame, "✅ Good spine", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                elif key == 'head_knee_dist' and value <= GOOD_HEAD_KNEE_DIST:
                    cv2.putText(frame, "✅ Head over knee", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                elif key == 'foot_angle' and GOOD_FOOT_ANGLE[0] <= value <= GOOD_FOOT_ANGLE[1]:
                    cv2.putText(frame, "✅ Good foot", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_pos += 30
        
        cv2.putText(frame, f"Phase: {metrics.get('phase', 'Unknown')}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y_pos += 30
        if metrics.get('bat'):
            cv2.putText(frame, f"Bat Angle: {metrics['bat']['angle']:.1f}°", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        out.write(frame)
        frame_count += 1
        print(f"Average FPS: {frame_count / (time.time() - start_time):.2f}", end='\r')
    
    out.release()
    cap.release()
    print(f"\nAnnotated video saved to {OUTPUT_VIDEO_PATH}")
    
    if not os.path.exists(OUTPUT_VIDEO_PATH) or os.path.getsize(OUTPUT_VIDEO_PATH) == 0:
        print("Warning: Video file is empty or not created!")
        return None, None
    
    plot_smoothness(metrics_history)
    evaluation = generate_evaluation(metrics_history)
    with open(EVALUATION_PATH, 'w') as f:
        json.dump(evaluation, f, indent=4)
    print(f"Evaluation saved to {EVALUATION_PATH}")
    
    return OUTPUT_VIDEO_PATH, evaluation

# Streamlit App
st.title("Cover Drive Analysis App")

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi"])

if uploaded_file is not None:
    temp_input_path = "temp_input.mp4"
    with open(temp_input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.write("Processing video...")
    video_path, evaluation = process_video(temp_input_path)
    
    if video_path and evaluation:
        with open(video_path, "rb") as video_file:
            video_bytes = video_file.read()
        st.video(video_bytes)
        
        st.subheader("Evaluation Scores")
        st.json(evaluation)
        
        st.download_button(
            label="Download Annotated Video",
            data=video_bytes,
            file_name="annotated_video.mp4",
            mime="video/mp4"
        )
        with open(EVALUATION_PATH, "rb") as eval_file:
            st.download_button(
                label="Download Evaluation",
                data=eval_file,
                file_name="evaluation.json",
                mime="application/json"
            )
    else:
        st.error("Failed to process video. Please check the input.")

if os.path.exists(temp_input_path):
    os.remove(temp_input_path)