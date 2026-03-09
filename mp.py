import cv2
import numpy as np
import pyttsx3  # <--- NEW: Text-to-Speech Library
from deepface import DeepFace
from sklearn.cluster import KMeans
from collections import Counter
import webcolors
import os

# --- Utility Functions for Color Detection (Unchanged) ---
def get_dominant_color(image_bgr, k=5):
    """Finds the dominant BGR color of an image region using K-Means Clustering."""
    if image_bgr.size == 0:
        return "N/A", (0, 0, 0)
    
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pixels = img_rgb.reshape((img_rgb.shape[0] * img_rgb.shape[1], 3))
    
    pixel_sums = np.sum(pixels, axis=1)
    filtered_pixels = pixels[(pixel_sums > 100) & (pixel_sums < 700)]
    
    if len(filtered_pixels) < 100:
        return "UNKNOWN", (0, 0, 0)
        
    try:
        clt = KMeans(n_clusters=k, n_init='auto', random_state=42, max_iter=300)
        clt.fit(filtered_pixels)
        
        labels = clt.labels_
        label_counts = Counter(labels)
        dominant_label = label_counts.most_common(1)[0][0]
        dominant_rgb = clt.cluster_centers_[dominant_label].astype(int)
        
        return rgb_to_name(dominant_rgb), dominant_rgb
    except Exception:
        return "ERROR", (0, 0, 0)


def rgb_to_name(rgb_tuple):
    """Converts an RGB tuple to the closest recognizable color name."""
    try:
        min_distance = float('inf')
        closest_name = "Unknown"
        
        for hex_code, name in webcolors.CSS3_HEX_TO_NAMES.items():
            r_c, g_c, b_c = webcolors.hex_to_rgb(hex_code)
            distance = ((r_c - rgb_tuple[0]) ** 2 + 
                        (g_c - rgb_tuple[1]) ** 2 + 
                        (b_c - rgb_tuple[2]) ** 2)
            
            if distance < min_distance:
                min_distance = distance
                closest_name = name.capitalize()
        
        return closest_name
    except:
        return f"RGB({rgb_tuple[0]},{rgb_tuple[1]},{rgb_tuple[2]})"

# --- 1. Real-Time Object Detection (Unchanged) ---
def real_time_person_detector(img):
    """
    Uses OpenCV's HOG Detector to find people in the frame.
    """
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    resized_img = cv2.resize(img, (640, 480))
    (rects, weights) = hog.detectMultiScale(resized_img, winStride=(4, 4), padding=(8, 8), scale=1.05)
    
    original_h, original_w, _ = img.shape
    scale_x = original_w / 640
    scale_y = original_h / 480
    
    detections = []
    
    for rect, confidence_array in zip(rects, weights):
        x, y, w, h = rect
        
        confidence = confidence_array[0] if isinstance(confidence_array, np.ndarray) and confidence_array.ndim > 0 else confidence_array
        
        # Confidence threshold lowered to 0.4
        if confidence > 0.4: 
            x_orig = int(x * scale_x)
            y_orig = int(y * scale_y)
            w_orig = int(w * scale_x)
            h_orig = int(h * scale_y)
            
            detections.append(('person', confidence, x_orig, y_orig, w_orig, h_orig))
    
    return detections

# --- 2. Main Webcam Processing Function (TTS Added) ---
def start_webcam_analysis():
    # Initialize TTS Engine ONCE before the loop
    try:
        engine = pyttsx3.init()
        # You can adjust speed (rate) or voice here if needed
        # engine.setProperty('rate', 150) 
    except Exception as e:
        print(f"Error initializing pyttsx3: {e}. Audio output disabled.")
        engine = None

    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam. Check if the camera is connected or in use.")
        return

    print("\n--- Starting Real-Time Analysis ---")
    print("Press 'q' to quit.")
    if engine:
        print("Audio output is ENABLED.")
    else:
        print("Audio output is DISABLED.")

    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Failed to capture image frame.")
            break

        img = cv2.flip(frame, 1)
        
        object_detections = real_time_person_detector(img)
        
        emotion = "N/A"
        dominant_color_name = "N/A"

        tts_messages = []

        for i, (label, confidence, x, y, w, h) in enumerate(object_detections):
            # ... [Coordinate and Box Logic Unchanged] ...
            x1, y1, x2, y2 = int(x), int(y), int(x + w), int(x + h)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img.shape[1], x2), min(img.shape[0], y2)
            
            box_color = (0, 255, 0) # Green for person

            # --- Facial Emotion Detection (Unchanged) ---
            face_y2 = y1 + (y2 - y1) // 4 
            face_box = img[y1 : face_y2, x1 : x2]
            
            if face_box.size > 0 and (x2-x1) > 50 and (face_y2-y1) > 50:
                try:
                    face_analysis_results = DeepFace.analyze(
                        img_path=face_box, actions=['emotion'], enforce_detection=False,
                        detector_backend='opencv', silent=True
                    )
                    if face_analysis_results and 'dominant_emotion' in face_analysis_results[0]:
                        emotion = face_analysis_results[0]['dominant_emotion'].upper()
                except Exception:
                    emotion = "Face Error"

            # --- Clothing Color Detection (Unchanged) ---
            cloth_y1 = y1 + (y2 - y1) // 3
            cloth_y2 = y1 + 2 * (y2 - y1) // 3
            cloth_roi = img[cloth_y1:cloth_y2, x1:x2]
            
            dominant_color_name, dominant_rgb = get_dominant_color(cloth_roi, k=5)
            
            # --- Draw Annotations (Unchanged) ---
            if isinstance(dominant_rgb, np.ndarray):
                color_bgr = tuple(dominant_rgb.tolist())[::-1]
            elif isinstance(dominant_rgb, tuple):
                color_bgr = dominant_rgb[::-1]
            else:
                color_bgr = (0, 0, 0) 
            
            cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)
            
            cv2.putText(img, f"Emotion: {emotion}", (x1, y1 - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.putText(img, f"Cloth: {dominant_color_name}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_bgr, 2)
            
            # --- Generate Simple TTS Message ---
            tts_message = f"{emotion.capitalize()}. {dominant_color_name.capitalize()}."
            tts_messages.append(tts_message)


        # --- SPEAK THE MESSAGE (NEW TTS LOGIC) ---
        if tts_messages and engine:
            message_to_speak = tts_messages[0]
            print(f"TTS Output: {message_to_speak}")
            
            # The actual speaking commands:
            engine.say(message_to_speak)
            engine.runAndWait()


        # Display the resulting frame
        cv2.imshow('Real-Time Object and Emotion Analysis (Press Q to quit)', img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    
    # Stop the TTS engine
    if engine:
        engine.stop()
        
    print("\nApplication closed.")

# --- EXECUTE SCRIPT ---
start_webcam_analysis()