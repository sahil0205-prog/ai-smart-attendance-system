"""
AI-Based Smart Attendance System
================================
A contactless facial-recognition attendance logging application built with
Python, OpenCV (Haar Cascade + LBPH Face Recognizer), and SQLite3.

Features:
1. Automated SQLite3 database setup (usin iners & attendance_logs tables).
2. Webcam face enrollment (captures 30 grayscale face samples per user).
3. Local LBPH Deep/Computer-Vision model training (saved as trainer.yml).
4. Real-time contactless attendance recognition with duplicate-entry prevention
   (each registered person is marked Present once per calendar date).
5. One-click CSV attendance report export for auditing.

Prerequisites:
    pip install opencv-contrib-python numpy

Author: Sahil Patil (Pune, India)
"""

import csv
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# CONFIGURATION PATHS
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "face_dataset"
MODEL_PATH = BASE_DIR / "trainer.yml"
DB_PATH = BASE_DIR / "attendance.db"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ---------------------------------------------------------------------------
# 1. SQLITE DATABASE LAYER
# ---------------------------------------------------------------------------
def init_database() -> None:
    """Create the SQLite database and required tables if they do not exist."""
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    roll_no TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    att_date TEXT NOT NULL,
                    att_time TEXT NOT NULL,
                    status TEXT DEFAULT 'Present',
                    UNIQUE(user_id, att_date),
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
                """
            )
            conn.commit()
    except sqlite3.Error as exc:
        print(f"[DB ERROR] Could not initialize database: {exc}")


def register_user_in_db(roll_no: str, full_name: str, department: str) -> int | None:
    """Insert a new student/employee into SQLite and return their numeric ID."""
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO users (roll_no, full_name, department, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (roll_no, full_name, department, datetime.now().isoformat(timespec="seconds")),
            )
            conn.commit()
            return cursor.lastrowid
    except sqlite3.IntegrityError:
        print(f"[WARN] Roll/Employee ID '{roll_no}' already exists.")
        return None
    except sqlite3.Error as exc:
        print(f"[DB ERROR] Failed to register user: {exc}")
        return None


def get_user_map() -> dict[int, tuple[str, str]]:
    """Return a mapping of {user_id: (roll_no, full_name)}."""
    mapping: dict[int, tuple[str, str]] = {}
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            for uid, roll_no, full_name in cursor.execute("SELECT id, roll_no, full_name FROM users"):
                mapping[uid] = (roll_no, full_name)
    except sqlite3.Error as exc:
        print(f"[DB ERROR] Failed to fetch users: {exc}")
    return mapping


def mark_attendance(user_id: int) -> bool:
    """
    Record attendance for today's date.
    Returns True if newly marked, False if already marked today.
    """
    now = datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR IGNORE INTO attendance_logs (user_id, att_date, att_time, status)
                VALUES (?, ?, ?, 'Present')
                """,
                (user_id, today_str, time_str),
            )
            conn.commit()
            return cursor.rowcount > 0
    except sqlite3.Error as exc:
        print(f"[DB ERROR] Could not log attendance: {exc}")
        return False


# ---------------------------------------------------------------------------
# 2. FACE ENROLLMENT (WEBCAM CAPTURE)
# ---------------------------------------------------------------------------
def enroll_new_person() -> None:
    """Register a user in SQLite and capture 30 face images for training."""
    roll_no = input("Enter Roll No / Employee ID: ").strip()
    full_name = input("Enter Full Name: ").strip()
    department = input("Enter Department (e.g., Computer Eng): ").strip() or "General"

    if not roll_no or not full_name:
        print("[ERROR] Roll No and Full Name are required.")
        return

    user_id = register_user_in_db(roll_no, full_name, department)
    if user_id is None:
        return

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[CAMERA ERROR] Could not open webcam.")
        return

    print("[INFO] Look at the camera. Capturing 30 face samples... Press 'q' to cancel.")
    sample_count = 0

    try:
        while sample_count < 30:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                sample_count += 1
                face_crop = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
                img_file = DATASET_DIR / f"User.{user_id}.{sample_count}.jpg"
                cv2.imwrite(str(img_file), face_crop)

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 100), 2)
                cv2.putText(
                    frame,
                    f"Captured: {sample_count}/30",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 100),
                    2,
                )

            cv2.imshow("Smart Attendance — Face Enrollment", frame)
            if cv2.waitKey(100) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"[SUCCESS] Captured {sample_count} samples for {full_name} (ID: {user_id}).")


# ---------------------------------------------------------------------------
# 3. MODEL TRAINING (LBPH FACE RECOGNIZER)
# ---------------------------------------------------------------------------
def train_recognizer() -> None:
    """Train OpenCV's LBPH Face Recognizer on all enrolled face samples."""
    if not DATASET_DIR.exists():
        print("[WARN] No dataset folder found. Enroll at least one person first.")
        return

    faces: list[np.ndarray] = []
    labels: list[int] = []

    for img_path in DATASET_DIR.glob("User.*.jpg"):
        try:
            parts = img_path.name.split(".")
            user_id = int(parts[1])
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(user_id)
        except (ValueError, IndexError):
            continue

    if not faces:
        print("[WARN] No face images available for training.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.write(str(MODEL_PATH))
    print(f"[SUCCESS] Trained model on {len(faces)} samples across {len(set(labels))} user(s).")


# ---------------------------------------------------------------------------
# 4. LIVE CONTACTLESS ATTENDANCE RECOGNITION
# ---------------------------------------------------------------------------
def run_live_attendance() -> None:
    """Open webcam, recognize faces in real time, and log attendance in SQLite."""
    if not MODEL_PATH.exists():
        print("[WARN] Trained model not found. Run 'Train Model' first.")
        return

    user_map = get_user_map()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[CAMERA ERROR] Could not access webcam.")
        return

    print("[INFO] Live attendance active. Press 'q' to stop.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                face_roi = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
                predicted_id, confidence = recognizer.predict(face_roi)

                # Lower LBPH confidence score means a closer match (< 65 is strong)
                if confidence < 65 and predicted_id in user_map:
                    roll_no, full_name = user_map[predicted_id]
                    newly_marked = mark_attendance(predicted_id)
                    status_tag = "MARKED!" if newly_marked else "Logged Today"
                    label_text = f"{full_name} ({roll_no}) - {status_tag}"
                    color = (0, 200, 100)
                else:
                    label_text = "Unknown Face"
                    color = (0, 80, 230)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.imshow("AI Smart Attendance — Live Scanner", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# 5. CSV REPORT EXPORT
# ---------------------------------------------------------------------------
def export_attendance_csv() -> None:
    """Export all attendance records joined with user details to a CSV file."""
    output_file = BASE_DIR / f"attendance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            rows = cursor.execute(
                """
                SELECT u.roll_no, u.full_name, u.department, a.att_date, a.att_time, a.status
                FROM attendance_logs a
                JOIN users u ON a.user_id = u.id
                ORDER BY a.att_date DESC, a.att_time DESC
                """
            ).fetchall()

        with open(output_file, mode="w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["Roll_No", "Full_Name", "Department", "Date", "Time", "Status"])
            writer.writerows(rows)

        print(f"[SUCCESS] Exported {len(rows)} record(s) to {output_file.name}")
    except Exception as exc:
        print(f"[EXPORT ERROR] Could not write CSV report: {exc}")


# ---------------------------------------------------------------------------
# MAIN CLI MENU
# ---------------------------------------------------------------------------
def main() -> None:
    init_database()
    while True:
        print("\n=== AI-BASED SMART ATTENDANCE SYSTEM ===")
        print("1. Enroll New Student / Employee")
        print("2. Train Face Recognition Model")
        print("3. Start Live Contactless Attendance")
        print("4. Export Attendance Report (CSV)")
        print("5. Exit")

        choice = input("Select an option (1-5): ").strip()
        if choice == "1":
            enroll_new_person()
        elif choice == "2":
            train_recognizer()
        elif choice == "3":
            run_live_attendance()
        elif choice == "4":
            export_attendance_csv()
        elif choice == "5":
            print("Goodbye!")
            break
        else:
            print("[WARN] Invalid choice. Please enter 1-5.")


if __name__ == "__main__":
    main()