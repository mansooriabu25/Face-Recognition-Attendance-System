import streamlit as st
import cv2
from facenet_pytorch import MTCNN, InceptionResnetV1
from train import train_classifier
from PIL import Image
import torch
import pickle
import numpy as np

def register_person():
    name = st.text_input("Enter Name", key="register_name")
    age = st.number_input("Enter Age", min_value=1, max_value=120, step=1, key="register_age")
    gender = st.selectbox("Select Gender", ["Male", "Female"], key="register_gender")

    start_btn = st.button("Start Registration", key="register_start")

    if not name:
        st.warning("Please enter a name to start registration.")
        return

    if start_btn:
        mtcnn = MTCNN()
        resnet = InceptionResnetV1(pretrained='vggface2').eval()

        st.info("Starting webcam. Make sure your face is visible.")
        cap = cv2.VideoCapture(0)
        embeddings = []
        collected = 0
        stframe = st.empty()

        while cap.isOpened() and collected < 30:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to read from webcam.")
                break

            frame = cv2.flip(frame, 1)
            face = mtcnn(frame)
            if face is not None:
                embedding = resnet(face.unsqueeze(0)).detach().numpy().flatten()
                embeddings.append(embedding)
                collected += 1
                cv2.putText(frame, f"Collected: {collected}/30", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            stframe.image(Image.fromarray(img_rgb), channels="RGB")

        cap.release()
        cv2.destroyAllWindows()

        if collected == 0:
            st.error("No face collected. Registration failed.")
            return

        # Load existing embeddings
        try:
            data = pickle.load(open("embeddings.pkl", "rb"))
        except FileNotFoundError:
            data = {}

        # --- Function to check duplicate face ---
        def is_duplicate_face(new_embedding, data, threshold=0.9):
            for existing_name, info in data.items():
                for emb in info["embeddings"]:
                    dist = np.linalg.norm(new_embedding - emb)
                    if dist < threshold:
                        return existing_name
            return None

        # Check if face already exists
        first_emb = embeddings[0]   # take first embedding as reference
        duplicate_person = is_duplicate_face(first_emb, data)

        if duplicate_person:
            st.error(f"⚠️ This face is already registered as '{duplicate_person}'!")
            return
     
        # Save new person
        data[name] = {
            "embeddings": embeddings,
            "age": int(age),
            "gender": gender
        }

        pickle.dump(data, open("embeddings.pkl", "wb"))
        st.success(f"✅ {name} registered successfully!")
        
        # Automatically retrain classifier
        train_classifier()
