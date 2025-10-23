import numpy as np
from datetime import datetime, timedelta
import uuid

class FaceTracker:
    """Tracks individual faces across frames with time-based validation"""
    
    def __init__(self, config):
        self.trackers = {}  # {tracker_id: tracker_data}
        self.config = config
        
    def find_matching_tracker(self, embedding):
        """Find if this face already has an active tracker"""
        for tracker_id, tracker_data in self.trackers.items():
            distance = np.linalg.norm(embedding - tracker_data["embedding"])
            if distance < self.config["similarity_threshold"]:
                return tracker_id
        return None
    
    def create_tracker(self, embedding, box):
        """Create a new face tracker"""
        tracker_id = str(uuid.uuid4())[:8]
        current_time = datetime.now()
        
        self.trackers[tracker_id] = {
            "embedding": embedding,
            "first_seen": current_time,
            "last_seen": current_time,
            "total_duration": 0.0,
            "name": "Unknown",
            "age": "-",
            "gender": "-",
            "recorded": False,
            "box": box,
            "box_history": [box]
        }
        return tracker_id
    
    def update_tracker(self, tracker_id, embedding, box):
        """Update existing tracker with new detection"""
        tracker = self.trackers[tracker_id]
        current_time = datetime.now()
        
        # Check if face disappeared for too long
        time_since_last_seen = (current_time - tracker["last_seen"]).total_seconds()
        
        if time_since_last_seen > self.config["disappear_threshold"]:
            # Face was gone too long, reset timer
            tracker["first_seen"] = current_time
            tracker["total_duration"] = 0.0
        else:
            # Update total duration
            tracker["total_duration"] = (current_time - tracker["first_seen"]).total_seconds()
        
        # Update tracking info
        tracker["last_seen"] = current_time
        tracker["embedding"] = embedding  # Update with latest embedding
        tracker["box"] = box
        
        # Smooth box movement
        tracker["box_history"].append(box)
        if len(tracker["box_history"]) > 5:
            tracker["box_history"].pop(0)
    
    def get_smoothed_box(self, tracker_id):
        """Get smoothed box coordinates"""
        tracker = self.trackers[tracker_id]
        boxes = tracker["box_history"]
        
        if len(boxes) == 0:
            return tracker["box"]
        
        # Average last few boxes for smooth movement
        avg_box = np.mean(boxes, axis=0).astype(int)
        return tuple(avg_box)
    
    def set_identity(self, tracker_id, name, age, gender):
        """Set recognized identity for a tracker"""
        if tracker_id in self.trackers:
            self.trackers[tracker_id]["name"] = name
            self.trackers[tracker_id]["age"] = age
            self.trackers[tracker_id]["gender"] = gender
    
    def mark_as_recorded(self, tracker_id):
        """Mark tracker as recorded in database"""
        if tracker_id in self.trackers:
            self.trackers[tracker_id]["recorded"] = True
    
    def should_record(self, tracker_id, marked_today):
        """Check if this tracker should be recorded"""
        if tracker_id not in self.trackers:
            return False
        
        tracker = self.trackers[tracker_id]
        
        return (
            tracker["total_duration"] >= self.config["required_duration"] and
            tracker["name"] not in marked_today and
            not tracker["recorded"]
        )
    
    def get_status(self, tracker_id, marked_today):
        """Get current status of a tracker"""
        if tracker_id not in self.trackers:
            return "Unknown"
        
        tracker = self.trackers[tracker_id]
        
        if tracker["name"] == "Unknown":
            return "Unregistered"
        
        if tracker["name"] in marked_today:
            return "Already Marked"
        
        if tracker["recorded"]:
            return "Recorded"
        
        if tracker["total_duration"] >= self.config["required_duration"]:
            return "Ready to Record"
        
        return "Tracking"
    
    def get_progress_percentage(self, tracker_id):
        """Get progress towards required duration"""
        if tracker_id not in self.trackers:
            return 0
        
        tracker = self.trackers[tracker_id]
        progress = (tracker["total_duration"] / self.config["required_duration"]) * 100
        return min(progress, 100)
    
    def cleanup_stale_trackers(self, max_age_seconds=30):
        """Remove trackers that haven't been seen recently"""
        current_time = datetime.now()
        stale_ids = []
        
        for tracker_id, tracker_data in self.trackers.items():
            time_since_last_seen = (current_time - tracker_data["last_seen"]).total_seconds()
            if time_since_last_seen > max_age_seconds:
                stale_ids.append(tracker_id)
        
        for tracker_id in stale_ids:
            del self.trackers[tracker_id]
    
    def get_tracker_info(self, tracker_id):
        """Get all info about a tracker"""
        return self.trackers.get(tracker_id, None)
    
    def get_all_active_trackers(self):
        """Get all currently active trackers"""
        current_time = datetime.now()
        active = {}
        
        for tracker_id, tracker_data in self.trackers.items():
            time_since_last_seen = (current_time - tracker_data["last_seen"]).total_seconds()
            if time_since_last_seen <= self.config["disappear_threshold"]:
                active[tracker_id] = tracker_data
        
        return active
    
    def format_duration(self, tracker_id):
        """Format duration as MM:SS"""
        if tracker_id not in self.trackers:
            return "00:00"
        
        duration = self.trackers[tracker_id]["total_duration"]
        minutes = int(duration // 60)
        seconds = int(duration % 60)
        return f"{minutes:02d}:{seconds:02d}"
    
    def format_required_duration(self):
        """Format required duration as MM:SS"""
        duration = self.config["required_duration"]
        minutes = int(duration // 60)
        seconds = int(duration % 60)
        return f"{minutes:02d}:{seconds:02d}"