import cv2                           
import mediapipe as mp              
import numpy as np                  
import os                           

mp_face_mesh = mp.solutions.face_mesh

# Face mesh landmark indices for eye detection and measurements (from MediaPipe)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]    # Left eye contour points
RIGHT_EYE = [33,  160, 158, 133, 153, 144]    # Right eye contour points
LEFT_PUPIL  = 468                              # Left pupil center
RIGHT_PUPIL = 473                              # Right pupil center

# maps measurement name to landmark indices (start, end)
MEASUREMENTS = {
    "face_height":  (10,  152),    
    "face_width":   (234, 454),    
    "eye_width_L":  (362, 263),    
    "eye_width_R":  (33,  133),    
    "nose_width":   (129, 358),   
    "nose_height":  (6,   4),     
    "mouth_width":  (61,  291),    
}

EAR_THRESHOLD = 0.21    # EAR threshold for detecting closed eyes
CONSEC_FRAMES = 2       # Number of frames eyes must be closed for to count as blink

def eye_aspect_ratio(lm, eye_indices, w, h):
    """Calculate Eye Aspect Ratio (EAR) to detect blinks.
    Input:
        lm: Face landmarks from MediaPipe
        eye_indices: List of landmark indices for the eye
        w, h: Frame width and height in pixels
    Returns:
        EAR value (lower = eye more closed)
    """
    points = [(lm[i].x * w, lm[i].y * h) for i in eye_indices]
    A = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    B = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    C = np.linalg.norm(np.array(points[0]) - np.array(points[3]))
    return (A + B) / (2.0 * C)

def get_pixel_dist(lm, i1, i2, w, h):
    """Calculate Euclidean distance between two landmarks in pixels.
    Input:
        lm: Face landmarks
        i1, i2: Landmark indices
        w, h: Frame dimensions
    Returns:
        Distance in pixels
    """
    p1 = np.array([lm[i1].x * w, lm[i1].y * h])
    p2 = np.array([lm[i2].x * w, lm[i2].y * h])
    return np.linalg.norm(p1 - p2)

total_blinks  = 0                             
total_seconds = 0.0                          
all_measurements = {k: [] for k in MEASUREMENTS}  

video_files = [
    "Videos\GX010529.MP4"
    "Videos\GX010530.MP4",
    "Videos\GX010531.MP4",
    "Videos\GX010532.MP4",
    "Videos\GX010533.MP4",
    "Videos\GX010534.MP4",
    "Videos\GX010535.MP4",
    "Videos\GX010536.MP4",
    "Videos\GX010537.MP4",
    "Videos\GX010538.MP4",
    "Videos\GX010539.MP4",
    "Videos\GX010540.MP4",
    "Videos\GX010541.MP4",
    "Videos\GX010542.MP4",
    "Videos\GX010543.MP4",
    "Videos\GX010544.MP4",
    "Videos\GX010545.MP4",
    "Videos\GX010546.MP4",
    "Videos\GX010547.MP4",
    "Videos\GX010548.MP4",
]

for video_path in video_files:
    if not os.path.exists(video_path):
        print(f"Skipping (not found): {video_path}")
        continue

    print(f"\n Processing: {video_path}")
    cap = cv2.VideoCapture(video_path)
    fps        = cap.get(cv2.CAP_PROP_FPS)           # Frames per second
    n_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Total frame count
    duration   = n_frames / fps                      # Video length in seconds

    total_seconds += duration  

    blink_count   = 0                      # Blinks detected in this video
    frame_counter = 0                      # Consecutive closed-eye frames
    measurement_sample_count = 0           # Limit samples per video for speed

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,                   # Detect one face per frame
        refine_landmarks=True,             # Include pupil landmarks
        min_detection_confidence=0.5,      # Confidence threshold
        min_tracking_confidence=0.5        # Tracking confidence
    ) as face_mesh:

        while True:
            ret, frame = cap.read()      
            if not ret:                    
                break

            h, w = frame.shape[:2]                       # Get frame dimensions
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
            results = face_mesh.process(rgb)             # Detect face landmarks

            # Skip frame if no face detected
            if not results.multi_face_landmarks:
                continue

            # Extract landmarks for detected face
            lm = results.multi_face_landmarks[0].landmark

            # Calculate eye aspect ratio for both eyes
            left_ear  = eye_aspect_ratio(lm, LEFT_EYE,  w, h)   # Left eye EAR
            right_ear = eye_aspect_ratio(lm, RIGHT_EYE, w, h)   # Right eye EAR
            avg_ear   = (left_ear + right_ear) / 2.0             # Average EAR

            # Detect blinks based on eye closure duration
            if avg_ear < EAR_THRESHOLD:     # Eyes closed
                frame_counter += 1
            else:                           # Eyes open
                if frame_counter >= CONSEC_FRAMES:  # Was closed long enough?
                    blink_count += 1                # Count as blink
                frame_counter = 0           # Reset counter

            # Collect facial measurements 
            if measurement_sample_count < 100:
                # Calculate pupil distance to calibrate pixel-to-mm conversion
                ipd_px = get_pixel_dist(lm, LEFT_PUPIL, RIGHT_PUPIL, w, h)
                if ipd_px > 0:              
                    mm_per_px = 63.0 / ipd_px  
                    for name, (i1, i2) in MEASUREMENTS.items():
                        px = get_pixel_dist(lm, i1, i2, w, h)
                        all_measurements[name].append(px * mm_per_px)  
                    measurement_sample_count += 1

    cap.release()                 
    total_blinks += blink_count     
    print(f"   Duration : {duration:.1f}s  |  Blinks: {blink_count}")  # Print video stats

print("\n" + "="*45)
print("         COMBINED RESULTS (all videos)")
print("="*45)

# Calculate blink rate
blinks_per_sec = total_blinks / total_seconds  # Blinks per second

print(f"Total duration : {total_seconds:.1f} s  ({total_seconds/3600:.2f} hrs)")
print(f"Total blinks   : {total_blinks}")
print(f"Blink rate     : {blinks_per_sec:.4f} blinks/sec")
print(f"               = {blinks_per_sec * 60:.2f} blinks/min\n")

print("Facial measurements (averaged across all videos):")
print(f"  {'Measurement':<15} {'Mean (mm)':>10} {'Std (mm)':>10} {'Samples':>8}")
print(f"  {'-'*45}")
for name, values in all_measurements.items():  # For each measurement type
    if values:  
        mean = np.mean(values)                 # Calculate mean
        std  = np.std(values)                  # Calculate standard deviation
        print(f"  {name:<15} {mean:>10.1f} {std:>10.1f} {len(values):>8}")  # Print summary