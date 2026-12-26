
import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Cannot open webcam")
    exit()

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

window = "Webcam Diagnostic"

cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window, 1280, 720)

print("Camera started. Press ESC to exit.")

first_frame = True

while True:
    success, frame = camera.read()

    if not success:
        print("ERROR: Cannot capture image")
        break

    if first_frame:
        print("Actual camera resolution:", frame.shape[1], "x", frame.shape[0])
        print("Window dimensions:", cv2.getWindowImageRect(window))
        first_frame = False

    frame = cv2.flip(frame, 1)

    # Display the captured image without changing its resolution
    cv2.imshow(window, frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()

print("Camera stopped.")
