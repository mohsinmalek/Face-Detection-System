import streamlit as st
import cv2
import numpy as np
from PIL import Image

from pathlib import Path

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Face Detection System",
    page_icon="👤",
    layout="wide"
)

st.write("OpenCV Version:", cv2.__version__)
st.write("OpenCV Location:", cv2.__file__)
if not hasattr(cv2, "CascadeClassifier"):
    st.error("Incorrect OpenCV installation detected.")
    st.stop()

st.success("OpenCV loaded successfully!")
cascade_path = (
    Path(cv2.data.haarcascades)
    / "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(str(cascade_path))

if face_cascade.empty():
    st.error("Face detection model could not load.")
    st.stop()
# ---------------- HEADER ----------------

st.title("👤 AI Face Detection System")

st.markdown(
    "Upload an image and let Artificial Intelligence "
    "detect faces automatically."
)

st.divider()

# ---------------- LOAD FACE DETECTION MODEL ----------------

cascade_path = (
    Path(cv2.data.haarcascades)
    / "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(str(cascade_path))

if face_cascade.empty():
    st.error("Face detection model could not be loaded.")
    st.stop()

# ---------------- IMAGE UPLOAD ----------------

st.subheader("📸 Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    img = np.array(image)

    # Convert RGB to BGR
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    # ---------------- FACE DETECTION ----------------

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Draw rectangles around detected faces

    for (x, y, w, h) in faces:

        cv2.rectangle(
            img,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    # Convert BGR to RGB

    result_image = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # ---------------- DISPLAY RESULTS ----------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Original Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("Detection Result")

        st.image(
            result_image,
            use_container_width=True
        )

    st.divider()

    # ---------------- FACE COUNT ----------------

    st.subheader("📊 Detection Results")

    if len(faces) > 0:

        st.success(
            f"Successfully detected {len(faces)} face(s)!"
        )

    else:

        st.warning("No faces detected in this image.")

    st.metric(
        "Total Faces Detected",
        len(faces)
    )

else:

    st.info("Please upload an image to start face detection.")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "AI Face Detection System | Powered by Python and OpenCV"
)
