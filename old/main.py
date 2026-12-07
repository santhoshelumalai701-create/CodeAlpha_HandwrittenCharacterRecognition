import tensorflow as tf
import tensorflow_datasets as tfds

print("Loading EMNIST dataset...")

# Load the EMNIST ByClass dataset
(train_ds, test_ds), info = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

# Display dataset information
print("\nDataset loaded successfully!")

print("Dataset name:", info.name)
print("Number of training examples:", info.splits["train"].num_examples)
print("Number of testing examples:", info.splits["test"].num_examples)

# Display the number of character classes
num_classes = info.features["label"].num_classes

print("Number of character classes:", num_classes)

# Display one sample image
for image, label in train_ds.take(1):
    print("Image shape:", image.shape)
    print("Image data type:", image.dtype)
    print("Label:", label.numpy())

