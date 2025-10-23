import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import streamlit as st
import numpy as np

def train_classifier():
    st.subheader("Train Classifier")

    try:
        data = pickle.load(open("embeddings.pkl", "rb"))
    except FileNotFoundError:
        st.error("No embeddings found. Please register at least one person first.")
        return

    embeddings = []
    labels = []

    for name, info in data.items():
        for emb in info['embeddings']:
            embeddings.append(emb.flatten())
            labels.append(name)

    if len(embeddings) == 0:
        st.warning("No embeddings found to train.")
        return

    le = LabelEncoder()
    labels_num = le.fit_transform(labels)

    if len(set(labels_num)) < 2:
        st.warning("⚠️ Only 1 person registered. Skipping SVC training. Face recognition will still work.")
        return

    clf = SVC(kernel='linear', probability=True)
    clf.fit(embeddings, labels_num)

    with open("classifier.pkl", "wb") as f:
        pickle.dump((clf, le), f)

    st.success("✅ Classifier trained successfully!")

def recognize_face(face_embedding, threshold=0.9):
    try:
        data = pickle.load(open("embeddings.pkl", "rb"))
    except FileNotFoundError:
        return "Unknown"

    min_dist = float('inf')
    identity = "Unknown"

    for name, info in data.items():
        for emb in info['embeddings']:
            dist = np.linalg.norm(face_embedding - emb)
            if dist < min_dist:
                min_dist = dist
                identity = name

    if min_dist > threshold:
        identity = "Unknown"

    return identity
