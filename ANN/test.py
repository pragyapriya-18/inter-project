import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model = load_model("Food_detection_model.h5")
test_dir = 'test_set'

img_size = (128, 128)

for fname in os.listdir(test_dir):
    if fname.lower().endswith(('.jpg', '.png', '.jpeg', '.webp')):
        img_path = os.path.join(test_dir, fname)
        img = image.load_img(img_path, target_size=img_size)
        x = image.img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        pred = model.predict(x)
        label = 'Pizza' if pred[0][0]>0.5 else 'Burger'
        print(f"{fname}: {label}")







