import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# Page settings
st.set_page_config(page_title="Helmet Detection", layout="centered")

st.title("🪖 Helmet Detection System")
st.write("Upload an image to detect Helmet / No Helmet")

# Load YOLO model
@st.cache_resource
def load_model():
    model = YOLO("helmet_detection_model.pt")
    return model

model = load_model()

# Upload image
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Helmet"):
        with st.spinner("Running detection..."):

            img_array = np.array(image)

            # Prediction
            results = model.predict(img_array, conf=0.4)

            # Draw results
            annotated_frame = results[0].plot()
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

            st.image(annotated_frame, caption="Detection Result", use_container_width=True)
            st.success("Detection completed successfully")
