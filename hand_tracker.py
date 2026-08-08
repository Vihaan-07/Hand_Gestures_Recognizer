import os
os.environ['GLOG_minloglevel'] = '2'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

# this url is the link to the pre made model that can recognize 7 predefined gestures only
url = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
urllib.request.urlretrieve(url, "gesture_recognizer.task")

# here, we create a GestureRecognizer object 
base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
options = vision.GestureRecognizerOptions(base_options=base_options)
recognizer = vision.GestureRecognizer.create_from_options(options)

gesture_labels = [
    "left_point_up.jpg",
    "left_thumb_down.jpg",
    "left_thumb_up.jpg",
    "left_victory.jpg",
    "right_point_up.jpg",
    "right_thumb_down.jpg",
    "right_thumb_up.jpg",
    "right_victory.jpg",
]

# here, we create an image object that stores the image that we have in a specific mediapipe supported format
for label in gesture_labels:
    image = mp.Image.create_from_file(f"./assets/{label}")

    result = recognizer.recognize(image)

    if result.gestures:
        for i, gesture_list in enumerate(result.gestures):
            top_gesture = gesture_list[0]
            hand = result.handedness[i][0]
            print(f"Hand: {hand.category_name}, Gesture: {top_gesture.category_name}, Confidence: {top_gesture.score:.2f}")
    else:
        print("No gesture detected")