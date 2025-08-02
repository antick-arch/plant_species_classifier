import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
from PIL import Image

st.set_page_config(page_title="Plant Species Classifier", layout="centered")

st.title("Plant Species Classifier")
st.write("Upload a leaf image to predict its species.")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("models/plant_model.h5")
    return model

@st.cache_data
def load_encoder():
    with open("models/label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    return encoder

model = load_model()
encoder = load_encoder()

uploaded_file = st.file_uploader("Upload Leaf Image", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Leaf", use_container_width=True)

    try:
       
        img = Image.open(uploaded_file).convert("RGB")
        img = img.resize((64, 64))  
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)  

        if img_array.shape != (1, 64, 64, 3):
            st.error(f"Shape mismatch: expected (1, 64, 64, 3), got {img_array.shape}")
            st.stop()


        predictions = model.predict(img_array)
        pred_index = np.argmax(predictions)
        pred_label = encoder.inverse_transform([pred_index])[0]
        confidence = predictions[0][pred_index]

        st.success(f"Predicted Species: **{pred_label}**")
        st.metric(label="Confidence", value=f"{confidence:.2%}")

    except Exception as e:
        st.error(f"Something went wrong: {e}")
