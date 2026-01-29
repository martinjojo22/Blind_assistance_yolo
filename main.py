import cv2
from detector import ObjectDetector
from speech import speak
from collections import defaultdict

cap = cv2.VideoCapture(0)
detector = ObjectDetector()

object_count = defaultdict(int)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame, objects = detector.detect_objects(frame)

    for obj in objects:
        object_count[obj] += 1
        if object_count[obj] == 5:
            speak(obj)

    cv2.imshow("Blind Assistance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

