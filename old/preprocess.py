import tensorflow as tf
import tensorflow_datasets as tfds

# Load the EMNIST ByClass dataset
(train_ds, test_ds), info = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

print("Dataset loaded successfully!")

# Number of character classes
num_classes = info.features["label"].num_classes

# Preprocessing function
def preprocess_image(image, label):
    # Convert pixel values from 0-255 to 0-1
    image = tf.cast(image, tf.float32) / 255.0

    # Correct EMNIST image orientation
    image = tf.transpose(image, perm=[1, 0, 2])
    image = tf.image.flip_left_right(image)

    return image, label

# Apply preprocessing
train_ds = train_ds.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

# Shuffle and batch the training dataset
BATCH_SIZE = 128

train_ds = train_ds.shuffle(10000).batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

print("Preprocessing completed!")
print("Number of character classes:", num_classes)
print("Batch size:", BATCH_SIZE)

# Check one batch
for images, labels in train_ds.take(1):
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Minimum pixel value:", tf.reduce_min(images).numpy())
    print("Maximum pixel value:", tf.reduce_max(images).numpy())

