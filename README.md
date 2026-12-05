AI-Based Smart Attendance System

A contactless facial-recognition attendance logging platform built with Python, OpenCV (Haar Cascade + LBPH Face Recognizer), and SQLite3. Designed to replace manual roll calls and paper registers with automated, tamper-resistant attendance logs and instant CSV reporting.

Problem Solved

Manual attendance registers are slow, prone to proxy entries, and tedious to compile into monthly audits. This system automates face enrollment, model training, live contactless check-in, and structured database logging.

Key Features

Automated SQLite3 Database: Automatically creates attendance.db with relational users and attendance_logs tables.

Duplicate-Entry Prevention: Uses a UNIQUE(user_id, att_date) constraint so each registered student or employee is logged only once per calendar day.

Webcam Face Enrollment: Captures 30 standardized grayscale (200×200) face samples per user via webcam using Haar Cascade detection.

Local LBPH Model Training: Trains an OpenCV LBPH (Local Binary Patterns Histograms) recognizer locally and saves weights to trainer.yml.

Live Contactless Scanner: Recognizes faces in real time, overlays name/roll number and status on the camera feed, and writes timestamped logs to SQLite.

One-Click CSV Export: Exports joined user and attendance records into a timestamped attendance_report_YYYYMMDD_HHMMSS.csv file.

Tech Stack

Language: Python 3.10+

Computer Vision: OpenCV (opencv-contrib-python), NumPy

Database & Export: SQLite3, Python csv module

Installation & Usage

Clone this repository:

git clone https://github.com/<your-github-username>/ai-smart-attendance-system.git
cd ai-smart-attendance-system


Install the required dependencies:

pip install opencv-contrib-python numpy


Run the application:

python smart_attendance_system.py


Follow the interactive CLI menu:

Option 1: Enroll a new student/employee using your webcam.

Option 2: Train the LBPH face recognition model.

Option 3: Start live contactless attendance scanning (press q to stop).

Option 4: Export attendance logs to a CSV report.

Author

Sahil Patil — Independent Web & Software Developer, Pune, India
