import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image
import numpy as np

# Load EMNIST test data
test_ds = tfds.load(
    "emnist/byclass",
    split="test",
    as_supervised=True
)

# Find a real uppercase A
sample = test_ds.filter(
    lambda image, label: tf.equal(label, 10)
).take(1)

for image, label in sample:

    # Apply the same preprocessing used for training
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.transpose(image, perm=[1, 0, 2])
    image = tf.image.flip_left_right(image)

    # Save the processed dataset image
    image_array = image[:, :, 0].numpy()
    image_array = (image_array * 255).astype(np.uint8)

    Image.fromarray(image_array).save(
        "emnist_sample_A.png"
    )

    print("Expected character: A")
    print("Dataset image saved as emnist_sample_A.png")
    # Enlarge both images for comparison
from PIL import Image

sample = Image.open("emnist_sample_A.png")
debug = Image.open("debug_input.png")

sample = sample.resize((280, 280), Image.Resampling.NEAREST)
debug = debug.resize((280, 280), Image.Resampling.NEAREST)

sample.save("emnist_sample_A_large.png")
debug.save("debug_input_large.png")

print("Enlarged images saved successfully!")