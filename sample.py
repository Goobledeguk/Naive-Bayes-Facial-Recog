import cv2
import numpy as np
from sklearn.naive_bayes import GaussianNB


# Features
X = [
    # ROUND FACE (softer jaw, more circle-like)
    [0.88, 0.90, 0.65],
    [0.92, 0.85, 0.70],
    [0.90, 0.88, 0.68],
    [0.86, 0.92, 0.66],
    [0.93, 0.87, 0.72],

    # SQUARE FACE (straighter jaw, less circular)
    [1.00, 0.70, 0.82],
    [0.98, 0.72, 0.80],
    [1.02, 0.68, 0.85],
    [1.04, 0.65, 0.88],
    [0.99, 0.73, 0.83],
]

# Labels
y = [
     "round", "round", "round", "round", "round",
    "square", "square", "square", "square", "square"
]

# Train Naive Bayes Classifier
model = GaussianNB()
model.fit(X, y)

print("Model trained!")


#Face Detection 
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 
 "haarcascade_frontalface_default.xml")


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y2, w, h) in faces:
        cv2.rectangle(frame, (x, y2), (x + w, y2 + h), (255, 0, 0), 2)

        face_region = gray[y2:y2 + h, x:x + w]
        brightness = int(np.mean(face_region))

        features = np.array([[w, h, brightness]])

       
        fc = model.predict(features)[0]

        
        cv2.putText(frame, fc, (x, y2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    cv2.imshow("Naive Bayes Face  Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
