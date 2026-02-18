import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os

def train_telugu():
    # Dataset structure: dataset/0, dataset/1, ...
    DATASET_DIR = 'dataset'
    if not os.path.exists(DATASET_DIR):
        print("Dataset not found. Run generate_data.py first.")
        return

    # Image generators
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    
    train_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(64, 64),
        color_mode='grayscale',
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )
    
    val_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(64, 64),
        color_mode='grayscale',
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )
    
    num_classes = len(train_generator.class_indices)
    
    # Model
    model = models.Sequential([
        layers.Input(shape=(64, 64, 1)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("Starting training...")
    model.fit(train_generator, epochs=10, validation_data=val_generator)
    
    model.save('telugu_ocr_model.h5')
    print("Model saved as telugu_ocr_model.h5")

if __name__ == "__main__":
    train_telugu()
