import streamlit as st
import cv2
import numpy as np
from scipy.spatial import distance as dist
import time
import mediapipe as mp

# Page configuration
st.set_page_config(
    page_title="Drowsiness Detection System",
    page_icon="👁️",
    layout="wide"
)

def eye_aspect_ratio(eye_landmarks):
    """Calculate Eye Aspect Ratio (EAR) using eye landmarks"""
    # Vertical eye landmarks
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    # Horizontal eye landmarks
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    
    ear = (A + B) / (2.0 * C)
    return ear

def get_eye_landmarks(landmarks, eye_indices, frame_width, frame_height):
    """Extract eye landmarks"""
    eye_points = []
    for idx in eye_indices:
        x = int(landmarks[idx].x * frame_width)
        y = int(landmarks[idx].y * frame_height)
        eye_points.append([x, y])
    return np.array(eye_points)

def lip_distance(landmarks, frame_width, frame_height):
    """Calculate Mouth Aspect Ratio (MAR) for yawn detection"""
    # Vertical mouth landmarks
    # Top lip (center top)
    top = landmarks[13]
    # Bottom lip (center bottom)
    bottom = landmarks[14]
    
    # Horizontal mouth landmarks (left and right corners)
    left = landmarks[78]
    right = landmarks[308]
    
    # Calculate distances
    vertical_dist = abs((bottom.y - top.y) * frame_height)
    horizontal_dist = abs((right.x - left.x) * frame_width)
    
    # Mouth Aspect Ratio (MAR) - similar to EAR but for mouth
    # When mouth is closed: MAR is small
    # When mouth is open (yawn): MAR is large
    if horizontal_dist > 0:
        mar = vertical_dist / horizontal_dist
    else:
        mar = 0
    
    return mar

def main():
    st.title("👁️ Real-Time Drowsiness Detection System")
    st.markdown("---")

    # Sidebar for configuration
    st.sidebar.header("⚙️ Configuration")
    
    EYE_AR_THRESH = st.sidebar.slider(
        "Eye Aspect Ratio Threshold",
        min_value=0.1,
        max_value=0.5,
        value=0.25,
        step=0.01,
        help="Lower values = more sensitive to eye closure"
    )
    
    EYE_AR_CONSEC_FRAMES = st.sidebar.slider(
        "Consecutive Frames for Alert",
        min_value=10,
        max_value=50,
        value=20,
        step=5,
        help="Number of frames before triggering drowsiness alert"
    )
    
    YAWN_THRESH = st.sidebar.slider(
        "Yawn Threshold (MAR)",
        min_value=0.3,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="Mouth Aspect Ratio threshold - higher = less sensitive"
    )
    
    # Add consecutive frames for yawn to avoid false positives
    YAWN_CONSEC_FRAMES = st.sidebar.slider(
        "Yawn Consecutive Frames",
        min_value=3,
        max_value=15,
        value=5,
        step=1,
        help="Frames to confirm yawn (reduces false alerts)"
    )

    # Camera selection
    camera_index = st.sidebar.selectbox("Camera Source", [0, 1, 2], index=0)
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Instructions:**
    - Click 'Start Detection' to begin
    - **MAR Values Guide:**
      - Normal (mouth closed): 0.1 - 0.4
      - Talking: 0.4 - 0.6
      - Yawning: 0.6 - 1.0+
    - Adjust thresholds based on real-time MAR values
    - Click 'Stop Detection' to end
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("**💡 Tip:** Watch the MAR value on screen while opening your mouth to find the right threshold!")

    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        start_button = st.button("🎥 Start Detection", type="primary")
        stop_button = st.button("⏹️ Stop Detection")
        video_placeholder = st.empty()
        
    with col2:
        st.subheader("📊 Status")
        status_placeholder = st.empty()
        metrics_placeholder = st.empty()
        alert_placeholder = st.empty()

    # MediaPipe Face Mesh indices for eyes
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    if start_button:
        # Initialize MediaPipe Face Mesh
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            st.error("Cannot access camera. Please check camera permissions.")
            return

        COUNTER = 0
        YAWN_COUNTER = 0
        frame_count = 0
        
        status_placeholder.success("🟢 Detection Active")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to read from camera")
                break
            
            frame = cv2.resize(frame, (640, 480))
            frame_height, frame_width = frame.shape[:2]
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            alert_text = []
            ear_value = 0
            distance_value = 0

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    landmarks = face_landmarks.landmark
                    
                    # Get eye landmarks
                    left_eye = get_eye_landmarks(landmarks, LEFT_EYE_INDICES, frame_width, frame_height)
                    right_eye = get_eye_landmarks(landmarks, RIGHT_EYE_INDICES, frame_width, frame_height)
                    
                    # Calculate EAR for both eyes
                    left_ear = eye_aspect_ratio(left_eye)
                    right_ear = eye_aspect_ratio(right_eye)
                    ear_value = (left_ear + right_ear) / 2.0
                    
                    # Calculate MAR (Mouth Aspect Ratio) for yawn
                    distance_value = lip_distance(landmarks, frame_width, frame_height)
                    
                    # Draw eye contours
                    left_eye_hull = cv2.convexHull(left_eye)
                    right_eye_hull = cv2.convexHull(right_eye)
                    cv2.drawContours(frame, [left_eye_hull], -1, (0, 255, 0), 2)
                    cv2.drawContours(frame, [right_eye_hull], -1, (0, 255, 0), 2)
                    
                    # Draw lip landmarks - better visualization
                    # Outer lip contour
                    outer_lip = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 61]
                    lip_points = []
                    for idx in outer_lip:
                        x = int(landmarks[idx].x * frame_width)
                        y = int(landmarks[idx].y * frame_height)
                        lip_points.append([x, y])
                    lip_points = np.array(lip_points)
                    cv2.drawContours(frame, [lip_points], -1, (0, 255, 0), 2)

                    # Drowsiness detection
                    if ear_value < EYE_AR_THRESH:
                        COUNTER += 1
                        if COUNTER >= EYE_AR_CONSEC_FRAMES:
                            cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                            cv2.rectangle(frame, (5, 5), (frame_width-5, frame_height-5), (0, 0, 255), 3)
                            alert_text.append("⚠️ DROWSINESS DETECTED!")
                    else:
                        COUNTER = 0

                    # Yawn detection with consecutive frames check
                    if distance_value > YAWN_THRESH:
                        YAWN_COUNTER += 1
                        if YAWN_COUNTER >= YAWN_CONSEC_FRAMES:
                            cv2.putText(frame, "YAWN ALERT!", (10, 70),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 165, 0), 3)
                            alert_text.append("😮 YAWN DETECTED!")
                    else:
                        YAWN_COUNTER = 0

                    # Display metrics on frame
                    cv2.putText(frame, f"EAR: {ear_value:.2f}", (480, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, f"Yawn: {distance_value:.2f}", (480, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Convert frame to RGB for Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            # Update metrics
            with metrics_placeholder.container():
                m1, m2, m3 = st.columns(3)
                
                # Color coding for EAR
                ear_color = "normal" if ear_value >= EYE_AR_THRESH else "inverse"
                m1.metric("Eye Aspect Ratio", f"{ear_value:.3f}", 
                         delta="Alert" if ear_value < EYE_AR_THRESH else "Normal",
                         delta_color=ear_color)
                
                # Color coding for Yawn
                yawn_color = "normal" if distance_value <= YAWN_THRESH else "inverse"
                m2.metric("MAR (Mouth Ratio)", f"{distance_value:.3f}",
                         delta="Yawning!" if distance_value > YAWN_THRESH else "Normal",
                         delta_color=yawn_color)
                
                m3.metric("Drowsy Frames", f"{COUNTER}/{EYE_AR_CONSEC_FRAMES}")
                
                prog_ear = min(ear_value / 0.4, 1.0)
                st.progress(prog_ear, text="Eye Openness Level")

            # Update alerts
            with alert_placeholder.container():
                if alert_text:
                    for alert in alert_text:
                        st.error(alert)
                else:
                    st.success("✅ No alerts")

            # Check for stop
            if stop_button:
                break

            frame_count += 1
            time.sleep(0.03)  # ~30 FPS

        cap.release()
        face_mesh.close()
        status_placeholder.info("🔴 Detection Stopped")

if __name__ == "__main__":
    main()