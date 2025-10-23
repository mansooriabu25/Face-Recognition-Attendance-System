"""
Configuration file for Automatic Face Attendance System
Adjust these parameters to tune system behavior
"""

# ==================== ATTENDANCE SETTINGS ====================

# Time required for a person to stay in frame before recording (in seconds)
REQUIRED_DURATION = 60  # 5 minutes (change to 10 for testing: quick demo)

# Grace period: How long a face can disappear before timer resets (in seconds)
DISAPPEAR_THRESHOLD = 10  # 10 seconds

# How often to cleanup stale trackers (in seconds)
CLEANUP_INTERVAL = 30  # 30 seconds


# ==================== FACE DETECTION SETTINGS ====================

# Face matching threshold (lower = stricter matching)
# Range: 0.4 (very strict) to 0.8 (lenient)
# Recommended: 0.6 for general use
SIMILARITY_THRESHOLD = 0.6

# Minimum face size to detect (in pixels)
MIN_FACE_SIZE = 40

# MTCNN detection thresholds [stage1, stage2, stage3]
# Higher values = faster but less sensitive
# Lower values = slower but more accurate
MTCNN_THRESHOLDS = [0.7, 0.8, 0.9]


# ==================== CAMERA SETTINGS ====================

# Camera resolution
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Camera FPS (higher = smoother but more resource intensive)
# Recommended: 60 for smooth display, 30 if lagging
CAMERA_FPS = 60

# Camera buffer size (1 = no lag, use latest frame)
CAMERA_BUFFER_SIZE = 1


# ==================== PERFORMANCE SETTINGS ====================

# Process face detection every N frames (higher = faster but less responsive)
# Recommended: 2 for good balance, 3-4 if lagging
DETECTION_INTERVAL = 3

# Scale factor for detection (lower = faster but less accurate)
# Range: 0.4 (very fast) to 0.8 (accurate)
# Recommended: 0.6 for balance
DETECTION_SCALE = 0.4

# Number of frames to smooth box movement
BOX_SMOOTHING_FRAMES = 5


# ==================== UI SETTINGS ====================

# Box colors (BGR format for OpenCV)
COLOR_TRACKING = (0, 255, 255)      # Yellow - Person being tracked
COLOR_READY = (0, 165, 255)         # Orange - Ready to record (5 min reached)
COLOR_RECORDED = (0, 255, 0)        # Green - Successfully recorded
COLOR_ALREADY_MARKED = (255, 0, 0)  # Blue - Already marked today
COLOR_UNKNOWN = (0, 0, 255)         # Red - Not used (no registration)

# Text settings
FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Box thickness
BOX_THICKNESS = 2


# ==================== COMPILE CONFIG ====================

def get_config():
    """Get configuration dictionary"""
    return {
        # Attendance
        "required_duration": REQUIRED_DURATION,
        "disappear_threshold": DISAPPEAR_THRESHOLD,
        "cleanup_interval": CLEANUP_INTERVAL,
        
        # Detection
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "min_face_size": MIN_FACE_SIZE,
        "mtcnn_thresholds": MTCNN_THRESHOLDS,
        
        # Camera
        "camera_width": CAMERA_WIDTH,
        "camera_height": CAMERA_HEIGHT,
        "camera_fps": CAMERA_FPS,
        "camera_buffer_size": CAMERA_BUFFER_SIZE,
        
        # Performance
        "detection_interval": DETECTION_INTERVAL,
        "detection_scale": DETECTION_SCALE,
        "box_smoothing_frames": BOX_SMOOTHING_FRAMES,
        
        # UI
        "color_tracking": COLOR_TRACKING,
        "color_ready": COLOR_READY,
        "color_recorded": COLOR_RECORDED,
        "color_already_marked": COLOR_ALREADY_MARKED,
        "color_unknown": COLOR_UNKNOWN,
        "font": FONT,
        "font_scale": FONT_SCALE,
        "font_thickness": FONT_THICKNESS,
        "box_thickness": BOX_THICKNESS
    }


# ==================== PRESET CONFIGURATIONS ====================

def get_test_config():
    """Get configuration for testing (shorter durations)"""
    config = get_config()
    config["required_duration"] = 10  # 10 seconds instead of 5 minutes
    return config


def get_performance_config():
    """Get configuration optimized for performance (faster but less accurate)"""
    config = get_config()
    config["detection_interval"] = 4  # Process every 4 frames
    config["detection_scale"] = 0.5   # More aggressive downscaling
    config["camera_fps"] = 30         # Lower FPS
    return config


def get_accuracy_config():
    """Get configuration optimized for accuracy (slower but more accurate)"""
    config = get_config()
    config["detection_interval"] = 1         # Process every frame
    config["detection_scale"] = 0.8          # Less downscaling
    config["similarity_threshold"] = 0.5     # Stricter matching
    config["mtcnn_thresholds"] = [0.6, 0.7, 0.8]  # More sensitive detection
    return config
