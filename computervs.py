import cv2

img = cv2.imread("D:/AI_ML_Internship/Day 12/faces.jpg")

face_cascade = cv2.CascadeClassifier(
    "D:/AI_ML_Internship/Day 12/haarcascade_frontalface_default.xml"
)

if img is None:
    print("Image not found!")

elif face_cascade.empty():
    print("Face detection model not found!")

else:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, 1.1, 5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            img, (x, y), (x+w, y+h), (0, 255, 0), 2
        )

    print("Faces detected:", len(faces))

    cv2.imshow("Face Detection", img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()