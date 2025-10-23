# delete_person.py
import streamlit as st
import pickle
import os
import pandas as pd
from train import train_classifier

def delete_person():
    # st.subheader("🗑️ Delete a Person")

    try:
        data = pickle.load(open("embeddings.pkl", "rb"))
    except FileNotFoundError:
        st.warning("No registered people found.")
        return

    names = list(data.keys())
    if not names:
        st.warning("No registered people found.")
        return

    person_to_delete = st.selectbox("Select Person to Delete", names)
    delete_btn = st.button("Delete", key="delete_person")

    if delete_btn:
        if person_to_delete in data:
            # Remove from embeddings
            data.pop(person_to_delete)
            pickle.dump(data, open("embeddings.pkl", "wb"))

            # Remove from attendance records
            records_file = "records.csv"
            if os.path.exists(records_file):
                df = pd.read_csv(records_file)
                df = df[df["Name"] != person_to_delete]
                df.to_csv(records_file, index=False)

            st.success(f"✅ {person_to_delete} deleted successfully!")
            train_classifier()  # retrain automatically
        else:
            st.error("Person not found.")
