# backend.py
from fastapi import FastAPI, UploadFile, File
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
import numpy as np
from PIL import Image
import io

# --- Define custom layer ---
class GetItem(Layer):
    def __init__(self, index=None, **kwargs):
        super(GetItem, self).__init__(**kwargs)
        self.index = index

    def call(self, inputs):
        # Assuming inputs shape is (batch, features)
        return inputs[:, self.index]

    def get_config(self):
        config = super(GetItem, self).get_config()
        config.update({"index": self.index})
        return config

# --- Load model ---
model = load_model("cattle_breed_model.h5", custom_objects={"GetItem": GetItem})

# --- Initialize FastAPI ---
app = FastAPI()

@app.get("/")
def home():
    return {"message": "Cattle Breed Identifier API is running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # Resize / preprocess as needed (example assumes 224x224)
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # batch dimension

    # Make prediction
    # Replace with actual model.predict logic
    try:
        preds = model.predict(img_array)
        # Dummy example for breed prediction
        predicted_index = np.argmax(preds, axis=1)[0]
        return {"predicted_index": int(predicted_index)}
    except Exception as e:
        return {"error": str(e)}
