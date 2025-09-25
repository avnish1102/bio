import cv2
from keras.models import model_from_json
import numpy as np

# Load model
json_file = open(r"C:\projects\Bio vision AI based Secure and accurate visual expression analysis System\emotiondetector.json", "r")
model_json = json_file.read()
json_file.close()
model = model_from_json(model_json)
model.load_weights(r"C:\projects\Bio vision AI based Secure and accurate visual expression analysis System\emotiondetector.h5")

# Haar cascade
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

def extract_features(image):
    feature = np.expand_dims(image, axis=-1)   # shape (48,48,1)
    feature = np.expand_dims(feature, axis=0)  # shape (1,48,48,1)
    return feature / 255.0

# Webcam
webcam = cv2.VideoCapture(0)
labels = {0:'angry', 1:'disgust', 2:'fear', 3:'happy', 4:'neutral', 5:'sad', 6:'surprise'}

while True:
    ret, im = webcam.read()
    if not ret:
        break

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (48, 48))

        img = extract_features(face_img)
        pred = model.predict(img, verbose=0)
        prediction_label = labels[pred.argmax()]

        # Draw
        cv2.rectangle(im, (x, y), (x+w, y+h), (255,0,0), 2)
        cv2.putText(im, prediction_label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

    cv2.imshow("Output", im)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key to quit
        break

webcam.release()
cv2.destroyAllWindows()
