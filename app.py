import streamlit as st
import pandas as pd
import os
from datetime import datetime
import pickle
from register import register_person
from attendance import start_attendance
from config import get_config

# Page configuration
st.set_page_config(
    page_title="Face Recognition Attendance System",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'attendance_active' not in st.session_state:
    st.session_state.attendance_active = False
if 'cap' not in st.session_state:
    st.session_state.cap = None

# Header
st.markdown('<p class="main-header">👤 Face Recognition Attendance System</p>', unsafe_allow_html=True)

# Create tabs
tab1,  tab3,  tab5, tab6 = st.tabs([
    "🏠 Home",
    # "📝 Registration", 
    "📹 Attendance",
    # "👥 Registered Persons",
    "📊 Records",
    "⚙️ Settings"
])

# ==================== HOME TAB ====================
with tab1:
    st.header("Welcome to the Attendance System")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("### 📝 Step 1: Register\nRegister new persons with their face data")
    
    with col2:
        st.success("### 📹 Step 2: Monitor\nContinuous attendance monitoring with time-based validation")
    
    with col3:
        st.warning("### 📊 Step 3: Review\nView and manage attendance records")
    
    st.markdown("---")
    
    # System Information
    st.subheader("📋 System Information")
    
    config = get_config()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**⏱️ Attendance Settings:**")
        st.write(f"- Required Duration: {config['required_duration']//60} minutes ({config['required_duration']} seconds)")
        st.write(f"- Grace Period: {config['disappear_threshold']} seconds")
        st.write(f"- Face Matching Threshold: {config['similarity_threshold']}")
    
    with col2:
        st.markdown("**🎥 Camera Settings:**")
        st.write(f"- Resolution: {config['camera_width']}x{config['camera_height']}")
        st.write(f"- Target FPS: {config['camera_fps']}")
        st.write(f"- Detection Interval: Every {config['detection_interval']} frames")
    
    st.markdown("---")
    
    # Statistics
    st.subheader("📈 Quick Statistics")
    
    # Count registered persons
    try:
        data = pickle.load(open("embeddings.pkl", "rb"))
        registered_count = len(data)
    except FileNotFoundError:
        registered_count = 0
    
    # Count today's records
    records_file = "records.csv"
    if os.path.exists(records_file):
        df_records = pd.read_csv(records_file)
        today_str = datetime.now().strftime("%d/%m/%Y")
        today_records = len(df_records[df_records["Face_ID"] == today_str])
        total_records = len(df_records)
    else:
        today_records = 0
        total_records = 0
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("👥 Registered Persons", registered_count)
    
    with col2:
        st.metric("📝 Today's Attendance", today_records)
    
    with col3:
        st.metric("📊 Total Records", total_records)
    
    st.markdown("---")
    
    # How it works
    st.subheader("🔍 How Time-Based Attendance Works")
    
    st.markdown("""
    1. **Continuous Monitoring**: Camera runs continuously detecting faces
    2. **Face Tracking**: Each detected face is tracked with a unique timer
    3. **Time Validation**: Person must stay in frame for **{} minutes** to mark attendance
    4. **Recognition**: Only registered persons are recorded
    5. **No Duplicates**: Same person cannot mark attendance twice in a day
    6. **Grace Period**: If face disappears for <10 seconds, timer continues
    """.format(config['required_duration']//60))
    
    st.info("💡 **Tip**: You can adjust the required duration and other settings in the Settings tab")

# ==================== REGISTRATION TAB ====================
# with tab2:
#     st.header("📝 Register New Person")
#     st.write("Enter person details and capture face samples")
#     register_person()

# ==================== ATTENDANCE TAB ====================
with tab3:
    st.header("📹 Continuous Attendance Monitoring")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if not st.session_state.attendance_active:
            if st.button("▶️ Start Monitoring", type="primary", use_container_width=True):
                st.session_state.attendance_active = True
                st.rerun()
        else:
            if st.button("⏹️ Stop Monitoring", type="secondary", use_container_width=True):
                st.session_state.attendance_active = False
                if st.session_state.cap is not None:
                    st.session_state.cap.release()
                    st.session_state.cap = None
                st.rerun()
    
    with col2:
        st.metric("Status", "🟢 Active" if st.session_state.attendance_active else "🔴 Inactive")
    
    if st.session_state.attendance_active:
        start_attendance()

# ==================== REGISTERED PERSONS TAB ====================
# with tab4:
#     st.header("👥 Registered Persons")
    
#     try:
#         data = pickle.load(open("embeddings.pkl", "rb"))
        
#         if len(data) == 0:
#             st.info("No persons registered yet. Go to Registration tab to add people.")
#         else:
#             st.success(f"Total Registered: {len(data)} persons")
            
#             # Search functionality
#             search_query = st.text_input("🔍 Search by name", "")
            
#             # Display as table
#             persons_list = []
#             for name, info in data.items():
#                 if search_query.lower() in name.lower() or search_query == "":
#                     persons_list.append({
#                         "Name": name,
#                         "Age": info.get("age", "-"),
#                         "Gender": info.get("gender", "-"),
#                         "Samples": len(info.get("embeddings", []))
#                     })
            
#             if persons_list:
#                 df_persons = pd.DataFrame(persons_list)
#                 st.dataframe(df_persons, use_container_width=True, hide_index=True)
                
#                 # Export option
#                 csv = df_persons.to_csv(index=False)
#                 st.download_button(
#                     label="📥 Download Registered Persons List",
#                     data=csv,
#                     file_name=f"registered_persons_{datetime.now().strftime('%Y%m%d')}.csv",
#                     mime="text/csv"
#                 )
                
#                 # Delete functionality
#                 st.markdown("---")
#                 st.subheader("🗑️ Delete Person")
#                 st.warning("⚠️ Warning: This action cannot be undone!")
                
#                 person_to_delete = st.selectbox("Select person to delete", [""] + list(data.keys()))
                
#                 if person_to_delete:
#                     if st.button(f"Delete {person_to_delete}", type="secondary"):
#                         del data[person_to_delete]
#                         pickle.dump(data, open("embeddings.pkl", "wb"))
#                         st.success(f"✅ {person_to_delete} deleted successfully!")
#                         st.rerun()
#             else:
#                 st.info("No persons found matching your search.")
    
#     except FileNotFoundError:
#         st.info("No persons registered yet. Go to Registration tab to add people.")

# ==================== RECORDS TAB ====================
with tab5:
    st.header("📊 Attendance Records")
    
    records_file = "records.csv"
    
    if os.path.exists(records_file):
        df_records = pd.read_csv(records_file)
        
        if len(df_records) == 0:
            st.info("No attendance records yet. Start monitoring to record attendance.")
        else:
            # Filters
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Date filter
                unique_dates = df_records["Date"].unique()
                selected_date = st.selectbox("📅 Filter by Date", ["All"] + list(unique_dates))
            
            with col2:
                # Name filter
                if "Name" in df_records.columns:
                    unique_names = df_records["Name"].unique()
                elif "Face_ID" in df_records.columns:
                    unique_names = df_records["Face_ID"].unique()
                else:
                    unique_names = []
                selected_name = st.selectbox("👤 Filter by Name", ["All"] + list(unique_names))
            
            with col3:
            #     # Gender filter
                unique_genders = df_records
            
            # # Apply filters
            filtered_df = df_records.copy()
            
            # Display statistics
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("📊 Total Records", len(df_records))
            
            with col2:
                st.metric("🔍 Filtered Records", len(filtered_df))
            
            with col3:
                today_str = datetime.now().strftime("%d/%m/%Y")
                today_count = len(df_records[df_records["Date"] == today_str])
                st.metric("📅 Today's Records", today_count)
            
            # Display filtered records
            st.markdown("---")
            st.subheader("📋 Records Table")
            st.dataframe(filtered_df, use_container_width=True, hide_index=True)
            
            # Export options
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                csv = filtered_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Filtered Records (CSV)",
                    data=csv,
                    file_name=f"attendance_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            with col2:
                # Export as Excel (if openpyxl is available)
                try:
                    from io import BytesIO
                    buffer = BytesIO()
                    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                        filtered_df.to_excel(writer, index=False, sheet_name='Attendance')
                    
                    st.download_button(
                        label="📥 Download Filtered Records (Excel)",
                        data=buffer.getvalue(),
                        file_name=f"attendance_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
                except ImportError:
                    st.info("Install openpyxl for Excel export: pip install openpyxl")
            
            # Delete functionality
            st.markdown("---")
            st.subheader("🗑️ Delete Records")
            st.warning("⚠️ Warning: This action cannot be undone!")
            
            delete_option = st.radio("Delete options:", ["Delete specific Face Id", "Clear all records"])
            
            if delete_option == "Delete specific Face Id":
                Fid_to_delete = st.selectbox("Select Face Id to delete", unique_names)
                if st.button(f"Delete records for {Fid_to_delete}", type="secondary"):
                    df_records = df_records[df_records["Face_ID"] != Fid_to_delete]
                    df_records.to_csv(records_file, index=False)
                    st.success(f"✅ Records for {Fid_to_delete} deleted!")
                    st.rerun()
            else:
                if st.button("Clear ALL records", type="secondary"):
                    confirm = st.checkbox("I understand this will delete ALL records permanently")
                    if confirm:
                        df_records = pd.DataFrame(columns=["Name", "Age", "Gender", "Date", "Time"])
                        df_records.to_csv(records_file, index=False)
                        st.success("✅ All records cleared!")
                        st.rerun()
    else:
        st.info("No attendance records yet. Start monitoring to record attendance.")

# ==================== SETTINGS TAB ====================
with tab6:
    st.header("⚙️ System Settings")
    
    config = get_config()
    
    st.subheader("⏱️ Attendance Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"**Required Duration:** {config['required_duration']//60} minutes ({config['required_duration']} seconds)")
        st.write("Time a person must stay in frame to mark attendance")
        
        st.info(f"**Grace Period:** {config['disappear_threshold']} seconds")
        st.write("Time allowed for face to disappear before resetting timer")
    
    with col2:
        st.info(f"**Face Matching Threshold:** {config['similarity_threshold']}")
        st.write("Lower = stricter matching (0.5-0.7 range)")
        
        st.info(f"**Cleanup Interval:** {config['cleanup_interval']} seconds")
        st.write("How often to remove stale trackers")
    
    st.markdown("---")
    st.subheader("🎥 Camera Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"**Resolution:** {config['camera_width']}x{config['camera_height']}")
        st.write("Camera capture resolution")
        
        st.info(f"**Target FPS:** {config['camera_fps']}")
        st.write("Frames per second (higher = smoother)")
    
    with col2:
        st.info(f"**Detection Interval:** Every {config['detection_interval']} frames")
        st.write("Process detection every N frames")
        
        st.info(f"**Detection Scale:** {config['detection_scale']}")
        st.write("Downscale factor for detection (0.4-0.8)")
    
    st.markdown("---")
    st.subheader("🎨 UI Settings")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.color_picker("Tracking Color", "#00FFFF", disabled=True)
        st.caption("Person being tracked")
    
    with col2:
        st.color_picker("Recorded Color", "#00FF00", disabled=True)
        st.caption("Successfully recorded")
    
    with col3:
        st.color_picker("Unknown Color", "#0000FF", disabled=True)
        st.caption("Unregistered person")
    
    st.markdown("---")
    st.subheader("📝 How to Modify Settings")
    
    st.code("""
# Edit config.py file to change settings:

# For testing (10 seconds instead of 5 minutes):
REQUIRED_DURATION = 10

# For production (5 minutes):
REQUIRED_DURATION = 300

# Adjust other parameters as needed
    """, language="python")
    
    st.info("💡 **Tip:** Modify the `config.py` file and restart the application for changes to take effect.")
    
    st.markdown("---")
    st.subheader("🔧 System Actions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔄 Retrain Classifier", use_container_width=True):
            try:
                from train import train_classifier
                with st.spinner("Training classifier..."):
                    train_classifier()
                st.success("✅ Classifier retrained successfully!")
            except Exception as e:
                st.error(f"Error training classifier: {e}")
    
    with col2:
        if st.button("📊 Generate Report", use_container_width=True):
            st.info("Report generation feature coming soon!")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Face Recognition Attendance System | Powered by MTCNN & InceptionResnetV1"
    "</div>",
    unsafe_allow_html=True
)