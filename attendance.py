import cv2
import os
import streamlit as st
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from PIL import Image
import torch
import time
from facenet_pytorch import MTCNN, InceptionResnetV1
from face_tracker import FaceTracker
from config import get_config

def start_attendance():
    """Continuous attendance monitoring with automatic enrollment"""
    
    # Load configuration
    config = get_config()
    
    # UI Setup
    st.subheader("🎥 Continuous Attendance Monitoring")
    st.info(f"⏱️ Stay in frame for {config['required_duration']//60} minutes to automatically mark attendance")
    
    frame_placeholder = st.empty()
    stats_placeholder = st.empty()
    
    # Initialize camera
    if 'cap' not in st.session_state or st.session_state.cap is None:
        st.session_state.cap = cv2.VideoCapture(0)
        st.session_state.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera_width"])
        st.session_state.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera_height"])
        st.session_state.cap.set(cv2.CAP_PROP_FPS, config["camera_fps"])
        st.session_state.cap.set(cv2.CAP_PROP_BUFFERSIZE, config["camera_buffer_size"])
        st.session_state.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    cap = st.session_state.cap

    # Initialize models
    if 'mtcnn' not in st.session_state:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        st.session_state.mtcnn = MTCNN(
            keep_all=True,
            device=device,
            min_face_size=config["min_face_size"],
            thresholds=config["mtcnn_thresholds"],
            post_process=False
        )
    if 'resnet' not in st.session_state:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        st.session_state.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    mtcnn = st.session_state.mtcnn
    resnet = st.session_state.resnet
    device = next(resnet.parameters()).device

    # Initialize face tracker
    tracker = FaceTracker(config)
    
    # Load existing records
    records_file = "records.csv"
    if os.path.exists(records_file):
        df_records = pd.read_csv(records_file)
    else:
        df_records = pd.DataFrame(columns=["Face_ID", "Date", "Time", "Duration"])

    today_str = datetime.now().strftime("%d/%m/%Y")
    marked_today = set(df_records.loc[df_records["Date"] == today_str, "Face_ID"].astype(str).tolist())
    
    # Store embeddings of recorded faces today to prevent duplicate recordings
    recorded_embeddings_today = {}

    # Tracking variables
    frame_count = 0
    last_cleanup_time = time.time()
    fps_start_time = time.time()
    fps_counter = 0
    current_fps = 0

    try:
        while st.session_state.attendance_active:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Unable to read from webcam.")
                break

            frame = cv2.flip(frame, 1)
            frame_count += 1
            fps_counter += 1

            # Calculate FPS
            if time.time() - fps_start_time > 1.0:
                current_fps = fps_counter
                fps_counter = 0
                fps_start_time = time.time()

            # Cleanup stale trackers periodically
            if time.time() - last_cleanup_time > config["cleanup_interval"]:
                tracker.cleanup_stale_trackers()
                last_cleanup_time = time.time()

            # Run detection every N frames
            if frame_count % config["detection_interval"] == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Downscale for faster detection
                scale = config["detection_scale"]
                small_frame = cv2.resize(rgb_frame, None, fx=scale, fy=scale, 
                                       interpolation=cv2.INTER_LINEAR)
                
                boxes, _ = mtcnn.detect(small_frame)
                
                if boxes is not None:
                    boxes = boxes / scale  # Scale back to original size

                    if boxes.ndim == 1:
                        boxes = np.expand_dims(boxes, axis=0)

                    # Process all faces
                    face_tensors = []
                    valid_boxes = []
                    
                    for box in boxes:
                        x1, y1, x2, y2 = [int(c) for c in box]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                        
                        if x2 - x1 <= 0 or y2 - y1 <= 0:
                            continue

                        face_rgb = rgb_frame[y1:y2, x1:x2]
                        if face_rgb.size == 0:
                            continue

                        face_pil = Image.fromarray(face_rgb)
                        face_tensor = mtcnn(face_pil)

                        if face_tensor is not None:
                            if face_tensor.ndim == 3:
                                face_tensor = face_tensor.unsqueeze(0)
                            face_tensors.append(face_tensor)
                            valid_boxes.append((x1, y1, x2, y2))

                    # Batch process all faces
                    if face_tensors:
                        batch_tensor = torch.cat(face_tensors, dim=0).to(device)
                        with torch.no_grad():
                            embeddings = resnet(batch_tensor).cpu().numpy()

                        # Process each detected face
                        for idx, emb in enumerate(embeddings):
                            box = valid_boxes[idx]
                            emb_flat = emb.flatten()
                            
                            # Check if this embedding was already recorded today
                            is_duplicate_today = False
                            matched_recorded_id = None
                            
                            for recorded_id, recorded_emb in recorded_embeddings_today.items():
                                distance = np.linalg.norm(emb_flat - recorded_emb)
                                if distance < config["similarity_threshold"]:
                                    is_duplicate_today = True
                                    matched_recorded_id = recorded_id
                                    break
                            
                            # Find or create tracker
                            tracker_id = tracker.find_matching_tracker(emb_flat)
                            
                            if tracker_id is None:
                                # New face detected - create tracker
                                tracker_id = tracker.create_tracker(emb_flat, box)
                            else:
                                # Update existing tracker
                                tracker.update_tracker(tracker_id, emb_flat, box)
                            
                            # If this face was already recorded today, mark it
                            if is_duplicate_today and matched_recorded_id:
                                face_id = matched_recorded_id
                                tracker.set_identity(tracker_id, face_id, "-", "-")
                                # Add to marked_today so it shows as already marked
                                marked_today.add(face_id)
                                tracker.mark_as_recorded(tracker_id)
                            else:
                                # Set name as Face ID (no registration needed)
                                face_id = f"Person_{tracker_id}"
                                tracker.set_identity(tracker_id, face_id, "-", "-")
                            
                            # Check if should record (5 minutes completed AND not already recorded)
                            if tracker.should_record(tracker_id, marked_today) and not is_duplicate_today:
                                tracker_info = tracker.get_tracker_info(tracker_id)
                                now = datetime.now()
                                
                                duration_min = int(tracker_info["total_duration"] // 60)
                                
                                new_record = pd.DataFrame([{
                                    "Face_ID": face_id,
                                    "Date": now.strftime("%d/%m/%Y"),
                                    "Time": now.strftime("%H:%M:%S"),
                                    "Duration": f"{duration_min} min"
                                }])
                                
                                df_records = pd.concat([df_records, new_record], ignore_index=True)
                                df_records.to_csv(records_file, index=False)
                                marked_today.add(face_id)
                                tracker.mark_as_recorded(tracker_id)
                                
                                # Store this embedding to prevent duplicates
                                recorded_embeddings_today[face_id] = emb_flat
                                
                                st.success(f"✅ Attendance marked for {face_id}!")
                                st.balloons()

            # Draw all active trackers
            active_trackers = tracker.get_all_active_trackers()
            
            for tracker_id, tracker_data in active_trackers.items():
                box = tracker.get_smoothed_box(tracker_id)
                x1, y1, x2, y2 = box
                
                face_id = f"Person_{tracker_id}"
                
                status = tracker.get_status(tracker_id, marked_today)
                progress = tracker.get_progress_percentage(tracker_id)
                duration_str = tracker.format_duration(tracker_id)
                required_str = tracker.format_required_duration()
                
                # Choose color based on status
                if status == "Recorded":
                    color = config["color_recorded"]
                    status_text = "✅ Recorded"
                elif status == "Already Marked":
                    color = config["color_already_marked"]
                    status_text = "✅ Already Marked"
                elif status == "Ready to Record":
                    color = config["color_ready"]
                    status_text = "⏰ Recording..."
                else:  # Tracking
                    color = config["color_tracking"]
                    status_text = f"⏱️ {duration_str}/{required_str} ({int(progress)}%)"
                
                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, config["box_thickness"])
                
                # Prepare label
                label = f"{face_id}"
                
                # Draw background for text
                text_lines = [label, status_text]
                y_offset = y1 - 10
                
                for line in reversed(text_lines):
                    (text_width, text_height), _ = cv2.getTextSize(
                        line, config["font"], config["font_scale"], config["font_thickness"]
                    )
                    
                    # Background rectangle
                    cv2.rectangle(frame, 
                                (x1, y_offset - text_height - 5), 
                                (x1 + text_width + 10, y_offset + 5), 
                                color, -1)
                    
                    # Text
                    cv2.putText(frame, line, (x1 + 5, y_offset), 
                              config["font"], config["font_scale"], 
                              (255, 255, 255), config["font_thickness"], cv2.LINE_AA)
                    
                    y_offset -= (text_height + 10)

            # Display stats
            stats_text = f"👥 Active: {len(active_trackers)} | 📝 Marked Today: {len(marked_today)} | 🎥 FPS: {current_fps}"
            cv2.putText(frame, stats_text, (10, frame.shape[0] - 10),
                      config["font"], 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # Display frame
            frame_placeholder.image(frame, channels="BGR", use_container_width=True)
            
            # Display stats in Streamlit
            stats_placeholder.info(
                f"**Active Faces:** {len(active_trackers)} | "
                f"**Marked Today:** {len(marked_today)} | "
                f"**FPS:** {current_fps}"
            )

    except Exception as e:
        st.error(f"Error during attendance: {e}")
        import traceback
        st.error(traceback.format_exc())
    finally:
        pass 