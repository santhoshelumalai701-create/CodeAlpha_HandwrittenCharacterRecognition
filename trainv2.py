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
print("Number of classes:", num_classes)


# ----------------------------------
# 2. Preprocess the images
# ----------------------------------
def preprocess_image(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.transpose(image, perm=[1, 0, 2])   # transpose ONLY, no flip
    return image, label


BATCH_SIZE = 128

train_ds = train_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
test_ds = test_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)

train_ds = train_ds.shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ----------------------------------
# 3. Build the CNN
# ----------------------------------
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(
        factor=0.08, fill_mode="constant", fill_value=0.0
    ),
    tf.keras.layers.RandomTranslation(
        height_factor=0.05, width_factor=0.05,
        fill_mode="constant", fill_value=0.0
    ),
], name="data_augmentation")

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    data_augmentation,

    tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(num_classes, activation="softmax"),
])


# ----------------------------------
# 4. Compile
# ----------------------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()


# ----------------------------------
# 5. Train
# ----------------------------------
print("\nStarting training...")
history = model.fit(train_ds, epochs=5, validation_data=test_ds)



# ----------------------------------
# 6. Evaluate
# ----------------------------------
test_loss, test_accuracy = model.evaluate(test_ds)
print("\nTest Loss:", test_loss)
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")


# ----------------------------------
# 7. Save
# ----------------------------------
model.save("handwritten_character_model_v2.keras")
print("\nModel saved successfully!")


import matplotlib.pyplot as plt

plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Training vs Validation Accuracy")
plt.savefig("training_curves.png")