import streamlit as st
import numpy as np
import joblib
from streamlit_drawable_canvas import st_canvas

@st.cache_resource
def load_artifact():
    model = joblib.load("models/mnist_mlp.pkl")
    data = np.load("models/test_data.npz")
    return model, data["X_test"], data["y_test"]

model, X_test, y_test = load_artifact()

st.set_page_config(page_title="MNIST Digit Classifier", layout="centered")
st.title("✏️ MNIST Digit Classifier Demo")

choice = st.radio("Choose input:", ("Use saved test sample", "Draw a digit"))

if choice == "Use saved test sample":
    idx = st.slider("Test sample index", 0, len(X_test)-1, 0)
    x = X_test[idx].reshape(28,28)
    if st.button("Predict this sample"):
        pred = model.predict(X_test[idx].reshape(1,-1))[0]
        proba = model.predict_proba(X_test[idx].reshape(1,-1))[0]
        confidence = proba.max() * 100
        
        # Check if prediction is correct
        is_correct = int(pred) == int(y_test[idx])
        status = "✅ Correct!" if is_correct else "❌ Incorrect"
        
        st.write(f"True label: **{int(y_test[idx])}** — Predicted: **{int(pred)}** — {status}")
        st.info(f"Confidence: **{confidence:.1f}%**")
        
        # Show top 3 predictions
        top_indices = proba.argsort()[-3:][::-1]
        st.write("**Top 3 predictions:**")
        for i, top_idx in enumerate(top_indices):
            st.write(f"{i+1}. Digit {top_idx}: {proba[top_idx]*100:.1f}%")
    st.image(x, width=200, clamp=True, channels="L")

else:
    st.write("🖌 Draw a digit in the box below (use white pen on black background)")

    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",  # white ink
        stroke_width=15,
        stroke_color="white",
        background_color="black",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="canvas",
    )

    if canvas_result.image_data is not None:
        # Convert drawing (280x280 RGBA) → grayscale 28x28
        img = np.array(canvas_result.image_data)
        gray = img[:, :, 0]  # take red channel (all are equal for grayscale)
        # Resize to 28x28
        from PIL import Image
        gray_img = Image.fromarray(gray.astype("uint8")).resize((28,28), Image.LANCZOS)
        arr = np.array(gray_img).astype("float32")
        
        # If background is white and digit dark, invert to match MNIST (background 0)
        if arr.mean() > 127:
            arr = 255 - arr
            
        arr = arr / 255.0
        flat = arr.reshape(1,-1)

        st.image(gray_img, width=150, caption="Your digit (28x28)")

        if st.button("Predict my drawing"):
            pred = model.predict(flat)[0]
            proba = model.predict_proba(flat)[0]
            confidence = proba.max() * 100
            
            st.success(f"✅ Predicted: **{int(pred)}**")
            st.info(f"Confidence: **{confidence:.1f}%**")
            
            # Show top 3 predictions
            top_indices = proba.argsort()[-3:][::-1]
            st.write("**Top 3 predictions:**")
            for i, idx in enumerate(top_indices):
                st.write(f"{i+1}. Digit {idx}: {proba[idx]*100:.1f}%")
