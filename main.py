import os
import pickle
import sqlite3
import time
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf
from kivy.app import App
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.lang import Builder
from kivy.properties import ObjectProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.screenmanager import Screen, ScreenManager
from mtcnn.mtcnn import MTCNN
from sklearn.metrics.pairwise import cosine_similarity

# --- Constants from your Notebook ---
IMG_SIZE = 160
THRESHOLD = 0.35  # Similarity threshold
DB_NAME = 'attendance.db'
EMBEDDINGS_FILE = 'embeddings.pkl'
TFLITE_MODEL = 'embedding_model.tflite'

# --- Database Setup ---
def init_database():
    """Creates the attendance table if it doesn't exist."""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT,
        timestamp_utc TEXT
    )
    ''')
    conn.commit()
    conn.close()

# --- Main Kivy Screen for Camera ---
class CameraScreen(Screen):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.detector = None
        self.interpreter = None
        self.enrolled_names = []
        self.enrolled_mats = None
        self.conn = None
        self.logged_students = set()
        self.capture = None

    def on_enter(self):
        """Called when the screen is shown. Initialize models and camera."""
        print("Loading models and camera...")
        try:
            # Load Face Detector
            self.detector = MTCNN()

            # Load TFLite model
            self.interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()

            # Load Enrolled Embeddings
            with open(EMBEDDINGS_FILE, 'rb') as f:
                enrolled = pickle.load(f)
            
            self.enrolled_names = list(enrolled.keys())
            self.enrolled_mats = np.stack([enrolled[n] for n in self.enrolled_names])
            print(f"Loaded {len(self.enrolled_names)} enrolled students.")

            # Connect to Database
            self.conn = sqlite3.connect(DB_NAME)
            self.logged_students.clear() # Clear session log

            # Start Camera
            self.capture = cv2.VideoCapture(0)
            if not self.capture.isOpened():
                raise Exception("Could not open video capture")

            # Start the camera update loop
            self.update_event = Clock.schedule_interval(self.update_frame, 1.0 / 20.0) # 20 FPS
            print("Initialization complete. Camera running.")

        except Exception as e:
            print(f"Error on_enter: {e}")
            if self.ids.camera_image:
                 self.ids.camera_image.text = f"Error: {e}"

    def on_leave(self):
        """Called when the screen is left. Release resources."""
        print("Releasing resources...")
        if self.update_event:
            self.update_event.cancel()
        if self.capture:
            self.capture.release()
        if self.conn:
            self.conn.close()
        cv2.destroyAllWindows()
        self.capture = None

    def update_frame(self, dt):
        """Called every frame to process video."""
        if not self.capture or not self.capture.isOpened():
            return

        ret, frame = self.capture.read()
        if not ret:
            return

        try:
            # Process frame
            processed_frame = self.process_recognition(frame)
            
            # Convert frame for Kivy
            buf = cv2.flip(processed_frame, 0).tobytes()
            texture = Texture.create(
                size=(processed_frame.shape[1], processed_frame.shape[0]), colorfmt='bgr'
            )
            texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
            
            # Display frame in the Image widget
            self.ids.camera_image.texture = texture
        except Exception as e:
            print(f"Error in update_frame: {e}")

    def process_recognition(self, frame):
        """Detects and identifies faces in a single frame."""
        
        # Detect faces
        # We use a smaller frame for detection to speed things up
        small_frame = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        # Using detector from notebook
        results = self.detector.detect_faces(rgb_small)

        for res in results:
            x, y, w, h = res['box']
            # Scale box back to original frame size
            x, y, w, h = x*2, y*2, w*2, h*2 
            
            # Ensure coordinates are valid
            x, y = max(0, x), max(0, y)
            face_img = frame[y:y+h, x:x+w]

            if face_img.size == 0:
                continue

            # Identify Face
            identity, best_score = self.identify_face(face_img)

            # Log attendance
            if identity not in ['Unknown', 'NoFace']:
                self.log_attendance(identity)
                color = (0, 255, 0) # Green
            else:
                color = (0, 0, 255) # Red
            
            # Draw bounding box and text
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            label = f"{identity} ({best_score:.2f})"
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame

    def identify_face(self, face_img):
        """
        Takes a cropped face image, preprocesses it, and identifies it.
        This replaces the notebook's `identify_face` and part of `extract_face`.
        """
        try:
            # Preprocess the face (resize, normalize)
            face = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
            face = face.astype('float32') / 255.0
            face_expanded = np.expand_dims(face, 0)

            # Get embedding using TFLite
            self.interpreter.set_tensor(self.input_details[0]['index'], face_expanded)
            self.interpreter.invoke()
            emb = self.interpreter.get_tensor(self.output_details[0]['index'])[0]

            # Compare with enrolled embeddings
            sims = cosine_similarity([emb], self.enrolled_mats)[0]
            best_idx = np.argmax(sims)
            best_score = sims[best_idx]
            
            # We use (1 - THRESHOLD) because your notebook uses 0.35, which 
            # looks like a distance. Cosine similarity is 1.0 for a perfect match.
            # If your 0.35 threshold was for cosine similarity directly, 
            # change this to `if best_score >= THRESHOLD:`
            if best_score >= (1.0 - THRESHOLD): 
                return self.enrolled_names[best_idx], best_score
            else:
                return 'Unknown', best_score
        except Exception as e:
            print(f"Error in identify_face: {e}")
            return 'NoFace', 0.0

    def log_attendance(self, student_id):
        """Logs attendance to DB, avoiding duplicates in this session."""
        if student_id in self.logged_students:
            return  # Already logged in this session
        
        try:
            ts = datetime.utcnow().isoformat()
            c = self.conn.cursor()
            c.execute("INSERT INTO attendance (student_id, timestamp_utc) VALUES (?, ?)", (student_id, ts))
            self.conn.commit()
            self.logged_students.add(student_id)
            print(f'Logged: {student_id} at {ts}')
            
            # Update the on-screen log
            self.ids.last_log_label.text = f"Last Log: {student_id}"
            
        except Exception as e:
            print(f"Error logging attendance: {e}")

# --- Kivy Screen for Viewing Logs ---
class LogScreen(Screen):
    def on_enter(self):
        """Called when the screen is shown. Load logs from DB."""
        self.load_logs()

    def load_logs(self):
        try:
            conn = sqlite3.connect(DB_NAME)
            c = conn.cursor()
            c.execute("SELECT student_id, timestamp_utc FROM attendance ORDER BY timestamp_utc DESC")
            records = c.fetchall()
            conn.close()

            if not records:
                self.ids.log_text.text = "No attendance records found."
                return

            # Format logs for display
            log_display = "Student ID -- Timestamp (UTC)\n"
            log_display += "--------------------------------\n"
            for record in records:
                log_display += f"{record[0]} -- {record[1]}\n"
            
            self.ids.log_text.text = log_display

        except Exception as e:
            self.ids.log_text.text = f"Error loading logs: {e}"

# --- Main App Class ---
class AttendanceApp(App):
    def build(self):
        # Initialize the database table first
        init_database()
        
        # Load the .kv file
        return Builder.load_file('main.kv')

if __name__ == '__main__':
    AttendanceApp().run()