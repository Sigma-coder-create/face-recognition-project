from flask import Flask, render_template, Response, jsonify
import face_recognition
import cv2
import os
from datetime import datetime
import csv

app = Flask(__name__)

known_faces = []
known_names = []
base = 'known_faces'

for person in os.listdir(base):
    folder = os.path.join(base, person)
    if not os.path.isdir(folder):
        continue
    for img in os.listdir(folder):
        path = os.path.join(folder, img)
        try:
            picture = face_recognition.load_image_file(path)
            encoding = face_recognition.face_encodings(picture)
            if encoding:
                known_faces.append(encoding[0])
                known_names.append(person)
        except:
            print("Can't load:", img)

attendance_file = 'attendance.csv'
logged_names = set()

if not os.path.exists(attendance_file):
    with open(attendance_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Name', 'Time'])

def mark_attendance(name):
    if name not in logged_names:
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(attendance_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([name, now])
        logged_names.add(name)

def generate_frames():
    video = cv2.VideoCapture(0)
    while True:
        success, frame = video.read()
        if not success:
            continue

        face_locs = face_recognition.face_locations(frame)
        face_encs = face_recognition.face_encodings(frame, face_locs)

        for enc, loc in zip(face_encs, face_locs):
            matches = face_recognition.compare_faces(known_faces, enc, tolerance=0.6)
            name = "Unknown"
            if True in matches:
                name = known_names[matches.index(True)]
                mark_attendance(name)

            top, right, bottom, left = loc
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/attendance')
def attendance():
    records = []
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                records.append(row)
    return jsonify(records)
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)