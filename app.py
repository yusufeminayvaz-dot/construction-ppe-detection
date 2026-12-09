
import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageOps
from pathlib import Path
from collections import Counter
import io

st.set_page_config(
    page_title="PPE Safety Detection",
    page_icon="👷",
    layout="wide"
)

@st.cache_resource
def load_model():
    return YOLO(str(Path(__file__).parent / "best.pt"))

model = load_model()

st.title("👷 PPE Safety Detection")
st.subheader("AI-Powered Construction Safety Analysis")

st.write(
    "Upload an image to detect construction workers, "
    "personal protective equipment and safety violations."
)

st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.25,
    max_value=0.95,
    value=0.50,
    step=0.05
)

st.sidebar.info("Model: Fine-tuned YOLO11 Nano")
st.sidebar.write("Object categories: 12")
st.sidebar.write("Training epochs: 30")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")
    except Exception:
        st.error("Invalid image file.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image)

    with st.spinner("Analyzing image..."):

        result = model.predict(
            source=image,
            conf=confidence,
            imgsz=640,
            verbose=False
        )[0]

    total = len(result.boxes)

    with col2:
        st.subheader("Detection Result")

        if total == 0:

            st.warning(
                "No relevant objects detected. "
                "Please upload a construction or "
                "PPE-related image."
            )

            st.image(image)

        else:

            output_image = Image.fromarray(
                result.plot()[:, :, ::-1]
            )

            st.image(output_image)

            buffer = io.BytesIO()
            output_image.save(buffer, format="PNG")

            st.download_button(
                label="Download Detection Result",
                data=buffer.getvalue(),
                file_name="detection_result.png",
                mime="image/png"
            )

    st.divider()

    st.metric("Total Detected Objects", total)

    if total > 0:

        detections = []
        categories = []

        for box in result.boxes:

            class_id = int(box.cls.item())
            score = float(box.conf.item())
            label = model.names[class_id]

            categories.append(label)

            detections.append({
                "Object": label,
                "Confidence": f"{score:.2%}"
            })

        if all(c.lower() == "person" for c in categories):
            st.warning(
                "People detected, but no specific "
                "PPE or construction equipment found."
            )
        else:
            st.success("Detection completed successfully!")

        st.subheader("Detection Details")
        st.dataframe(detections)

        st.subheader("Object Distribution")
        st.bar_chart(dict(Counter(categories)))

st.divider()
st.caption(
    "Construction PPE Object Detection | YOLO11 | Lab Assignment 2"
)
