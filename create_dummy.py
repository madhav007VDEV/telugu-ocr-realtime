import tensorflow as tf
from tensorflow.keras import layers, models

def create_dummy_model():
    model = models.Sequential([
        layers.Input(shape=(64, 64, 1)),
        layers.Conv2D(8, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(160, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    model.save('telugu_ocr_model.h5')
    print("Dummy model saved as telugu_ocr_model.h5")

if __name__ == "__main__":
    create_dummy_model()
