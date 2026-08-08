import cv2
import os
import time

# Folders for each letter
LETTERS = ['A', 'B', 'C', 'L', 'Y', "NONE"]
DATASET_DIR = 'dataset'

for letter in LETTERS:
    os.makedirs(os.path.join(DATASET_DIR, letter), exist_ok=True)

cap = cv2.VideoCapture(0)

print("Press a letter key (a, b, c, l, y, -) to capture 30 images for that letter.")
print("Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # this just puts the options for letters on the screen
    display_frame = frame.copy()
    cv2.putText(display_frame, "Press A/B/C/L/Y/- to capture, Q to quit",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Data Collection", display_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if chr(key).upper() in LETTERS or chr(key).upper() == "-":
        letter = chr(key).upper()
        if letter == "-":
            letter = "NONE"
        folder = os.path.join(DATASET_DIR, letter)

        # Quick countdown so you have time to get in position
        for countdown in [3, 2, 1]:
            ret, frame = cap.read()
            temp = frame.copy()
            cv2.putText(temp, f"Get ready: {countdown}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.imshow("Data Collection", temp)
            cv2.waitKey(1000)

        # Burst capture 30 images
        existing = len(os.listdir(folder))
        for i in range(30):
            ret, frame = cap.read()
            if not ret:
                break
            filename = os.path.join(folder, f"{letter}_{existing + i}.jpg")
            cv2.imwrite(filename, frame)

            temp = frame.copy()
            cv2.putText(temp, f"Capturing {letter}: {i+1}/30", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Data Collection", temp)
            cv2.waitKey(100)  # small delay between shots

        print(f"Captured 30 images for {letter}")

cap.release()
cv2.destroyAllWindows()