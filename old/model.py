import tensorflow as tf
import tensorflow_datasets as tfds

# ----------------------------------
# 1. Load the EMNIST dataset
# ----------------------------------

print("Loading EMNIST dataset...")

(train_ds, test_ds), info = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

num_classes = info.features["label"].num_classes

print("Dataset loaded successfully!")
print("Number of classes:", num_classes)


# ----------------------------------
# 2. Preprocess the images
# ----------------------------------

def preprocess_image(image, label):
    # Normalize pixel values
    image = tf.cast(image, tf.float32) / 255.0

    # Correct EMNIST image orientation
    image = tf.transpose(image, perm=[1, 0, 2])
    image = tf.image.flip_left_right(image)

    return image, label


BATCH_SIZE = 128

train_ds = train_ds.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

train_ds = train_ds.shuffle(10000).batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)


# ----------------------------------
# 3. Build the CNN model
# ----------------------------------

model = tf.keras.Sequential([

    # Input image: 28 x 28 pixels
    tf.keras.layers.Input(shape=(28, 28, 1)),

    # First convolution layer
    tf.keras.layers.Conv2D(
        32,
        kernel_size=(3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # Second convolution layer
    tf.keras.layers.Conv2D(
        64,
        kernel_size=(3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # Convert feature maps into a vector
    tf.keras.layers.Flatten(),

    # Fully connected layer
    tf.keras.layers.Dense(128, activation="relu"),

    # Output layer: 62 character classes
    tf.keras.layers.Dense(num_classes, activation="softmax")
])


# ----------------------------------
# 4. Compile the model
# ----------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN model created successfully!")

model.summary()


# ----------------------------------
# 5. Train the model
# ----------------------------------

print("\nStarting model training...")

history = model.fit(
    train_ds,
    epochs=3
)


# ----------------------------------
# 6. Evaluate the model
# ----------------------------------

print("\nEvaluating the model...")

test_loss, test_accuracy = model.evaluate(test_ds)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")


# ----------------------------------
# 7. Save the trained model
# ----------------------------------

model.save("handwritten_character_model.keras")

print("\nModel saved successfully!")
print("Step 6 completed!")