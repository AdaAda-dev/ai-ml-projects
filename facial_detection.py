"""
Face detection app (OpenCV + Streamlit).

Detects faces in a live webcam feed using the Viola-Jones algorithm (Haar
cascades), with adjustable detection parameters and optional frame saving.
The Haar cascade XML is loaded from a local path below; download
"haarcascade_frontalface_default.xml" from OpenCV and point the path at it
to run the app on your own machine.

Built as a checkpoint in my GoMyCode Data Scientist Bootcamp (2024).
"""

import cv2
import streamlit as st

face_cascade = cv2.CascadeClassifier("C:\\Users\\hp\\Downloads\\haarcascade_frontalface_default.xml")


def detect_faces(min_neighbors, scale_factor, save_images, rectangle_color):
    # Initialize the webcam
    cap = cv2.VideoCapture(0)
    while True:
        # Read the frames from the webcam
        ret, frame = cap.read()
        # Convert the frames to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Detect the faces using the face cascade classifier
        faces = face_cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)

        # Draw rectangles around the detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), rectangle_color,2)

        # Display the frames
        cv2.imshow('Face Detection using Viola-Jones Algorithm', frame)

        # Save images if the checkbox is checked
        if save_images:
            cv2.imwrite('detected_face.jpg', frame)

        # Exit the loop when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release the webcam and close all windows
    cap.release()
    cv2.destroyAllWindows()


def app():
    st.title("Face Detection using Viola-Jones Algorithm")
    st.write("Press the button below to start detecting faces from your webcam")

    # Add instructions on how to use the app
    st.markdown("### Instructions:")
    st.markdown("- Press 'Detect Faces' to start detecting faces.")
    st.markdown("- Use the sliders and color picker to adjust parameters.")
    st.markdown("- Check 'Save Images' to save images with detected faces.")

    # Add sliders for minNeighbors and scaleFactor
    min_neighbors = st.slider("minNeighbors", 1, 10, value=5)
    scale_factor = st.slider("scaleFactor", 1.1, 2.0, value=1.3)

    # Add color picker for rectangle color
    rectangle_color = st.color_picker("Rectangle Color", "#00FF00", "rgb")

    # Add checkbox to save images
    save_images = st.checkbox("Save Images")

    # Add a button to start detecting faces
    if st.button("Detect Faces"):
        # Call the detect_faces function with selected parameters
        detect_faces(min_neighbors, scale_factor, save_images, rectangle_color)


if __name__ == "__main__":
    app()