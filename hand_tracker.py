import cv2
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os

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

filepaths = [f"./assets/{label}" for label in gesture_labels]

DESIRED_HEIGHT = 480
DESIRED_WIDTH = 480

def resize_and_show(name, image):
  h, w = image.shape[:2]
  if h < w:
    img = cv2.resize(image, (DESIRED_WIDTH, math.floor(h/(w/DESIRED_WIDTH))))
  else:
    img = cv2.resize(image, (math.floor(w/(h/DESIRED_HEIGHT)), DESIRED_HEIGHT))
  cv2.imshow(name, img)
  cv2.waitKey(0)  # waits for a keypress before continuing
  cv2.destroyAllWindows()

images = {name: cv2.imread(name) for name in filepaths}
for name, image in images.items():
    resize_and_show(name, image)