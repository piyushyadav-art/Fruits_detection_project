# app.py

import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Fruits Prediction",
    page_icon="🍎",
    layout="centered"
)

# Load trained model
model = load_model("my_model (1).keras")

# 0: apple fruit
# 1: banana fruit
# 2: cherry fruit
# 3: chickoo fruit
# 4: grapes fruit
# 5: kiwi fruit
# 6: mango fruit
# 7: orange fruit
# 8: strawberry fruit

# Class names
class_names = [
    'apple fruit',
    'banana fruit',
    'cherry fruit',
    'chickoo fruit',
    'grapes fruit',
    'kiwi fruit',
    'mango fruit',
    'orange fruit',
    'strawberry fruit',
    'Not Known'
]

# Title
st.title("Fruits_prediction")

st.write("Upload a fruits image and the AI model will predict the name of fruits.")

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display uploaded image
    img = Image.open(uploaded_file)

    st.image(
        img,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Resize image
    img = img.resize((224, 224))

    # Convert image to array
    img_array = image.img_to_array(img)

    # Normalize
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction button
    if st.button("Predict"):

        with st.spinner("Predicting..."):

            # Predict
            prediction = model.predict(img_array)

            predicted_class = np.argmax(prediction)

            confidence = np.max(prediction) * 100

            predicted_name = class_names[predicted_class]

        # Show prediction
        st.success(f"Prediction: {predicted_name}")

        st.info(f"Confidence Score: {confidence:.2f}%")

        # Top 3 predictions
        st.subheader("Top 3 Predictions")

        top_3 = prediction[0].argsort()[-3:][::-1]

        for i in top_3:
            st.write(
                f"{class_names[i]} : {prediction[0][i]*100:.2f}%"
            )
# 0: apple fruit
# 1: banana fruit
# 2: cherry fruit
# 3: chickoo fruit
# 4: grapes fruit
# 5: kiwi fruit
# 6: mango fruit
# 7: orange fruit
# 8: strawberry fruit
