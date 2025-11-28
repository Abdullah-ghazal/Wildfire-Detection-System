import tensorflow as tf
from keras import layers, models

# Create a small dummy CNN model
model = models.Sequential([
    layers.Input(shape=(128,128,3)),
    layers.Conv2D(8, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(1, activation='sigmoid')
])

# Save it as fire_detection_model.h5 in the same folder
model.save("fire_detection_model.h5")

print("✅ Dummy model created successfully: fire_detection_model.h5")
