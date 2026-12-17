# Workshop-2: Object-Detection-Using-Web-Camera

## AIM

To perform real-time object detection on a live webcam video feed using a pre-trained YOLOv8 deep learning model in Python.

## EQUIPMENT / SOFTWARE REQUIRED

• Hardware: Computer/Laptop with an integrated or external webcam.
• Software: Python 3.x, Jupyter Notebook / IDE.
• Libraries: ultralytics (YOLOv8), opencv-python (cv2), matplotlib, and IPython.
• Pre-trained Weights: yolov8m.pt.

## PROCEDURE

1. Import the necessary Python libraries (YOLO from ultralytics, cv2, matplotlib.pyplot, and clear_output from IPython.display).
2. Load the pre-trained YOLOv8 medium model (yolov8m.pt).
3. Initialize video capture from the default system webcam using cv2.VideoCapture(0).
4. Verify that the webcam has opened successfully; otherwise, display an error message.
5. Start an infinite loop to continuously read frames from the live video stream.
6. Pass each captured frame into the YOLO model with a confidence threshold of 0.60 to detect objects.
7. Plot the detected bounding boxes, class labels, and confidence scores onto the frame.
8. Convert the color space of the annotated frame from BGR to RGB.
9. Clear the previous notebook output and render the updated frame in real time using Matplotlib.
10. Release the webcam resource and close all OpenCV windows once execution stops.

## PROGRAM

```
//python
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from IPython.display import clear_output

 // Load a more accurate YOLO model
model = YOLO("yolov8m.pt")

// Open webcam
cap = cv2.VideoCapture(0)

// Check if camera opened
if not cap.isOpened():
    print("Error: Could not open webcam.")
else:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        // Perform object detection
        results = model(
            frame,
            conf=0.60,       
            verbose=False
        )

        // Draw bounding boxes and labels
        annotated_frame = results[0].plot()

        // Convert BGR to RGB for Matplotlib
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        // Display in Jupyter
        clear_output(wait=True)
        plt.figure(figsize=(10, 8))
        plt.imshow(annotated_frame)
        plt.title("Real-Time Object Detection")
        plt.axis("off")
        plt.show()

// Release webcam
cap.release()
cv2.destroyAllWindows()
Use code with caution.

```

## OUTPUT

<img width="1038" height="766" alt="image" src="https://github.com/user-attachments/assets/55c8515c-203c-4b43-bacf-4c344d4622fe" />


## RESULT

Thus, real-time object detection using a webcam was successfully implemented with the YOLOv8 model in Python, accurately identifying objects and displaying bounding boxes with confidence scores on the live video feed.
