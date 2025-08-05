import face_recognition
import cv2
import os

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

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        continue

    face_locs = face_recognition.face_locations(frame)
    face_encs = face_recognition.face_encodings(frame, face_locs)

    for enc, loc in zip(face_encs, face_locs):
        matches = face_recognition.compare_faces(known_faces, enc, tolerance=0.6)
        name = "Unknown"
        if True in matches:
            name = known_names[matches.index(True)]

        top, right, bottom, left = loc
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()