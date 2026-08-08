import time
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

# this url is the link to the pre made model that can recognize 7 predefined gestures only
url = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
urllib.request.urlretrieve(url, "gesture_recognizer.task")


BaseOptions = mp.tasks.BaseOptions # tells MediaPipe where to find your model file
GestureRecognizer = vision.GestureRecognizer # This is the actual class that recognizes gestures
GestureRecognizerOptions = vision.GestureRecognizerOptions # This is for the setting up of GestureRecognizer
GestureRecognizerResult = vision.GestureRecognizerResult # The GestureRecognizer returns a GestureRecongizerResult object as output
VisionRunningMode = vision.RunningMode # This allows us to pick between static image, video file and live stream

latest_result = None

# what this does is that it takes the latest result that the recognizer got and updates it globlally
# this is a callback function: a function that you dont call explicitly but MediaPipe will call this everytime its done analyzing a frame
def result_callback(result: GestureRecognizerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result

# this is all the setting thst GestureRecognizer needs    
options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path='gesture_recognizer.task'), # gives the path of the model
    running_mode=VisionRunningMode.LIVE_STREAM, # tells it that its a live stream
    num_hands=2, 
    result_callback=result_callback
)

# create the GestureRecognizer object
recognizer = GestureRecognizer.create_from_options(options)

cap = cv2.VideoCapture(0)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow("Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()