import cv2
import mediapipe as mp
import numpy as np
import os
import json
import yt_dlp
from math import atan2, degrees
import time
import matplotlib.pyplot as plt

# Constants
VIDEO_URL = "https://youtube.com/shorts/vSX3IRxGnNY"
INPUT_VIDEO_PATH = "input_video.mp4"
OUTPUT_VIDEO_PATH = "output/annotated_video.mp4"
EVALUATION_PATH = "output/evaluation.json"
SMOOTHNESS_PLOT_PATH = "output/smoothness_plot.png"
TARGET_FPS = 30  # Normalize to this if needed
RESOLUTION = (640, 480)  # Downscale for speed
USE_RIGHT_LEG = False  # Set to True if left leg detection fails (e.g., left-handed batsman)

# Thresholds (example; based on cricket coaching norms, tightened foot angle)
GOOD_ELBOW_ANGLE = (100, 140)  # degrees
GOOD_SPINE_LEAN = (-10, 10)    # degrees from vertical
GOOD_HEAD_KNEE_DIST = 50       # pixels (horizontal projection)
GOOD_FOOT_ANGLE = (-45, 110)   # degrees from horizontal, tightened to exclude outliers

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False, min_detection_confidence=0.3)

def download_video(url, output_path):
    """Download video from YouTube URL."""
    ydl_opts = {
        'format': 'best',
        'outtmpl': output_path,
        'quiet': True
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    print(f"Video downloaded to {output_path}")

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
        # Set low-visibility keypoints to None
        for key, lm in keypoints.items():
            if lm.visibility < 0.5:
                keypoints[key] = None
        return keypoints, results.pose_landmarks
    return None, None

def calculate_angle(p1, p2, p3):
    """Calculate angle between three points (handles NormalizedLandmark or dict)."""
    if None in (p1, p2, p3):
        return None
    # Extract x, y coordinates
    x1, y1 = (p1.x, p1.y) if hasattr(p1, 'x') else (p1['x'], p1['y'])
    x2, y2 = (p2.x, p2.y) if hasattr(p2, 'x') else (p2['x'], p2['y'])
    x3, y3 = (p3.x, p3.y) if hasattr(p3, 'x') else (p3['x'], p3['y'])
    # Vectors: p2->p1 and p2->p3
    v1 = np.array([x1 - x2, y1 - y2])
    v2 = np.array([x3 - x2, y3 - y2])
    dot = np.dot(v1, v2)
    det = np.linalg.norm(v1) * np.linalg.norm(v2)
    angle = degrees(np.arccos(dot / det)) if det != 0 else None
    return angle

def get_metrics(keypoints, prev_metrics=None):
    """Compute biomechanical metrics from keypoints with optional interpolation."""
    metrics = {}
    
    # Front elbow angle (right-handed: right shoulder-elbow-wrist)
    metrics['elbow_angle'] = calculate_angle(
        keypoints['right_shoulder'], keypoints['right_elbow'], keypoints['right_wrist']
    )
    
    # Spine lean (mid-hip to mid-shoulder vs vertical)
    if all(k is not None for k in [keypoints['left_hip'], keypoints['right_hip']]):
        mid_hip = np.array([
            (keypoints['left_hip'].x + keypoints['right_hip'].x) / 2,
            (keypoints['left_hip'].y + keypoints['right_hip'].y) / 2
        ])
    else:
        mid_hip = None
    
    if all(k is not None for k in [keypoints['left_shoulder'], keypoints['right_shoulder']]):
        mid_shoulder = np.array([
            (keypoints['left_shoulder'].x + keypoints['right_shoulder'].x) / 2,
            (keypoints['left_shoulder'].y + keypoints['right_shoulder'].y) / 2
        ])
    else:
        mid_shoulder = None
    
    if mid_hip is not None and mid_shoulder is not None:
        spine_vector = [mid_shoulder[0] - mid_hip[0], mid_shoulder[1] - mid_hip[1]]
        vertical = [0, -1]  # Frame y-axis down is positive
        angle = degrees(atan2(spine_vector[1], spine_vector[0]) - atan2(vertical[1], vertical[0]))
        metrics['spine_lean'] = angle
    else:
        metrics['spine_lean'] = None
    
    # Head-over-knee distance (assume front knee is left unless USE_RIGHT_LEG)
    front_knee = 'right_knee' if USE_RIGHT_LEG else 'left_knee'
    if keypoints['head'] and keypoints[front_knee]:
        metrics['head_knee_dist'] = abs(keypoints['head'].x - keypoints[front_knee].x) * RESOLUTION[0]
    else:
        metrics['head_knee_dist'] = prev_metrics['head_knee_dist'] if prev_metrics and 'head_knee_dist' in prev_metrics else None
    
    # Front foot direction (ankle to knee vs horizontal)
    front_ankle = 'right_ankle' if USE_RIGHT_LEG else 'left_ankle'
    front_knee = 'right_knee' if USE_RIGHT_LEG else 'left_knee'
    if keypoints[front_ankle] and keypoints[front_knee]:
        ref_point = {'x': keypoints[front_knee].x + 1, 'y': keypoints[front_knee].y}
        metrics['foot_angle'] = calculate_angle(keypoints[front_ankle], keypoints[front_knee], ref_point)
    else:
        metrics['foot_angle'] = prev_metrics['foot_angle'] if prev_metrics and 'foot_angle' in prev_metrics else None
    
    # Log foot_angle for debugging
    if metrics['foot_angle'] is not None:
        print(f"Frame {frame_count}: foot_angle = {metrics['foot_angle']:.1f}°")
    
    return metrics

def generate_evaluation(metrics_history):
    """Generate final evaluation scores and feedback with adjusted scoring logic."""
    evaluation = {
        'footwork': {'score': 0, 'feedback': []},
        'head_position': {'score': 0, 'feedback': []},
        'swing_control': {'score': 0, 'feedback': []},
        'balance': {'score': 0, 'feedback': []},
        'follow_through': {'score': 0, 'feedback': []}
    }
    
    valid_metrics = [m for m in metrics_history if any(v is not None for v in m.values())]
    if not valid_metrics:
        evaluation['footwork']['feedback'] = ["No foot detections; check video angle"]
        return evaluation
    
    # Footwork: Based on foot_angle consistency, requiring 50% valid frames
    foot_angles = [m['foot_angle'] for m in valid_metrics if m['foot_angle'] is not None]
    if foot_angles:
        valid_count = sum(GOOD_FOOT_ANGLE[0] <= a <= GOOD_FOOT_ANGLE[1] for a in foot_angles)
        total_count = len(foot_angles)
        foot_score = min(10, int(10 * max(0, valid_count - 0.5 * total_count) / (0.5 * total_count))) if total_count > 0 else 0
        evaluation['footwork']['score'] = foot_score
        evaluation['footwork']['feedback'] = ["Good foot direction"] if foot_score >= 7 else ["Adjust foot angle toward crease"]
    else:
        evaluation['footwork']['feedback'] = ["No foot detections; check video angle"]
    
    # Head position: Based on head_knee_dist
    head_dists = [m['head_knee_dist'] for m in valid_metrics if m['head_knee_dist'] is not None]
    if head_dists:
        head_score = min(10, int(10 * sum(d <= GOOD_HEAD_KNEE_DIST for d in head_dists) / len(head_dists)))
        evaluation['head_position']['score'] = head_score
        evaluation['head_position']['feedback'] = ["Head well-aligned"] if head_score >= 7 else ["Keep head over front knee"]
    
    # Balance: Based on spine_lean
    spine_leans = [m['spine_lean'] for m in valid_metrics if m['spine_lean'] is not None]
    if spine_leans:
        balance_score = min(10, int(10 * sum(GOOD_SPINE_LEAN[0] <= s <= GOOD_SPINE_LEAN[1] for s in spine_leans) / len(spine_leans)))
        evaluation['balance']['score'] = balance_score
        evaluation['balance']['feedback'] = ["Stable balance"] if balance_score >= 7 else ["Maintain upright spine"]
    
    # Swing control and follow-through: Use elbow_angle as proxy
    elbow_angles = [m['elbow_angle'] for m in valid_metrics if m['elbow_angle'] is not None]
    if elbow_angles:
        swing_score = min(10, int(10 * sum(GOOD_ELBOW_ANGLE[0] <= e <= GOOD_ELBOW_ANGLE[1] for e in elbow_angles) / len(elbow_angles)))
        evaluation['swing_control']['score'] = swing_score
        evaluation['swing_control']['feedback'] = ["Smooth swing"] if swing_score >= 7 else ["Control elbow angle"]
        evaluation['follow_through']['score'] = swing_score
        evaluation['follow_through']['feedback'] = ["Good follow-through"] if swing_score >= 7 else ["Extend follow-through"]
    
    return evaluation

def plot_smoothness(metrics_history, output_path="output/smoothness_plot.png"):
    """Plot elbow angle and spine lean over time, save as PNG."""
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

if __name__ == "__main__":
    # Ensure output directory exists
    os.makedirs("output", exist_ok=True)
    
    # Download video if not already present
    if not os.path.exists(INPUT_VIDEO_PATH):
        download_video(VIDEO_URL, INPUT_VIDEO_PATH)
    
    # Open video
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print("Error opening video file")
        exit()
    
    # Get original FPS and set output
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, RESOLUTION)
    
    frame_count = 0
    metrics_history = []
    prev_metrics = None
    start_time = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize for speed
        frame = cv2.resize(frame, RESOLUTION)
        
        # Get keypoints and metrics
        keypoints, landmarks = get_keypoints(frame)
        front_ankle = 'right_ankle' if USE_RIGHT_LEG else 'left_ankle'
        front_knee = 'right_knee' if USE_RIGHT_LEG else 'left_knee'
        print("Landmarks:", bool(landmarks), "Front ankle:", bool(keypoints[front_ankle] if keypoints else False), "Front knee:", bool(keypoints[front_knee] if keypoints else False))
        metrics = get_metrics(keypoints, prev_metrics) if keypoints else {}
        metrics_history.append(metrics)
        prev_metrics = metrics.copy() if metrics else prev_metrics
        
        # Draw skeleton if landmarks
        if landmarks:
            mp_drawing.draw_landmarks(frame, landmarks, mp_pose.POSE_CONNECTIONS)
        
        # Overlays: Metrics and cues
        y_pos = 30
        for key, value in metrics.items():
            if value is not None:
                text = f"{key}: {value:.1f}{'°' if 'angle' in key else ' px'}"
                cv2.putText(frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_pos += 30
                
                # Feedback cues
                if key == 'elbow_angle':
                    if GOOD_ELBOW_ANGLE[0] <= value <= GOOD_ELBOW_ANGLE[1]:
                        cv2.putText(frame, "✅ Good elbow elevation", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, "❌ Adjust elbow", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    y_pos += 30
                elif key == 'spine_lean':
                    if GOOD_SPINE_LEAN[0] <= value <= GOOD_SPINE_LEAN[1]:
                        cv2.putText(frame, "✅ Good spine alignment", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, "❌ Adjust spine lean", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    y_pos += 30
                elif key == 'head_knee_dist':
                    if value <= GOOD_HEAD_KNEE_DIST:
                        cv2.putText(frame, "✅ Head over knee", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, "❌ Head not over front knee", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    y_pos += 30
                elif key == 'foot_angle':
                    if GOOD_FOOT_ANGLE[0] <= value <= GOOD_FOOT_ANGLE[1]:
                        cv2.putText(frame, "✅ Good foot direction", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, "❌ Adjust foot angle", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    y_pos += 30
        
        # Add camera alignment note
        cv2.putText(frame, "Check camera alignment if foot angle > 90°", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Write frame
        out.write(frame)
        frame_count += 1
        print(f"Average FPS: {frame_count / (time.time() - start_time):.2f}", end='\r')
    
    # Generate smoothness plot
    plot_smoothness(metrics_history)
    
    cap.release()
    out.release()
    print(f"\nAnnotated video saved to {OUTPUT_VIDEO_PATH}")
    
    # Generate and save evaluation
    evaluation = generate_evaluation(metrics_history)
    with open(EVALUATION_PATH, 'w') as f:
        json.dump(evaluation, f, indent=4)
    print(f"Evaluation saved to {EVALUATION_PATH}")