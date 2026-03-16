from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

app = Flask(__name__)

model = load_model("malaria_model.h5")


def prepare_image(file):

    img = Image.open(file).convert("RGB")
    img = img.resize((64, 64))

    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    return img


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    img = prepare_image(file)

    pred = model.predict(img)[0][0]

    print("Prediction =", pred)

    # stable threshold

    if pred > 0.7:
        result = "Parasitized"
        confidence = int(pred * 100)
        color = "red"

    else:
        result = "Uninfected"
        confidence = int((1 - pred) * 100)
        color = "green"

    return render_template(
        "result.html",
        result=result,
        confidence=confidence,
        color=color
    )


if __name__ == "__main__":
    app.run(debug=True)