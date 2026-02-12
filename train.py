import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# 1. Image Preprocessing (Resizing images to 224x224 as per your design)
train_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    'data/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary' # Because we have two types: Cattle vs Buffalo
)

# 2. Building the CNN Architecture (As per Slide 11)
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid') # Final classification output
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. Training the Model
print("Starting training... This may take a few minutes.")
model.fit(train_generator, epochs=10)

# 4. Saving the "Brain"
model.save('livestock_model.h5')
print("Training complete! Model saved as livestock_model.h5")