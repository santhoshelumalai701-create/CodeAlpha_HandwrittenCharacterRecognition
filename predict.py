import sys
import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter

model = tf.keras.models.load_model("handwritten_character_model_v2.keras")
characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def load_gray(path):
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("L")


def preprocess(path):
    img = load_gray(path)
    arr = np.array(img)

    mask = arr < 128
    if not mask.any():
        print("No handwritten character detected!")
        sys.exit()

    rows, cols = np.where(mask)
    img = img.crop((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1))

    # white ink on black background
    ink = Image.fromarray(255 - np.array(img))

    # fit into 20x20, keeping aspect ratio
    w, h = ink.size
    scale = 20 / max(w, h)
    ink = ink.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                     Image.Resampling.LANCZOS)

    canvas = np.zeros((28, 28), dtype=np.float32)
    nw, nh = ink.size
    x, y = (28 - nw) // 2, (28 - nh) // 2
    canvas[y:y + nh, x:x + nw] = np.array(ink, dtype=np.float32)

    # center by center of mass
    total = canvas.sum()
    cy = (canvas.sum(axis=1) * np.arange(28)).sum() / total
    cx = (canvas.sum(axis=0) * np.arange(28)).sum() / total
    canvas = np.roll(canvas, (round(14 - cy), round(14 - cx)), axis=(0, 1))

    # soften edges like EMNIST
    blurred = Image.fromarray(canvas.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5))
    Image.fromarray(np.array(blurred)).save("debug_input.png")

    out = np.array(blurred, dtype=np.float32) / 255.0
    return out[np.newaxis, :, :, np.newaxis]


def predict_character(path):
    x = preprocess(path)
    p = model.predict(x, verbose=0)[0]
    top = np.argsort(p)[-3:][::-1]
    print("\nPrediction:", characters[top[0]], f"({p[top[0]]*100:.2f}%)")
    print("\nTop 3:")
    for i in top:
        print(f"{characters[i]}: {p[i]*100:.2f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Example: python predict.py test_Z.png")
    else:
        predict_character(sys.argv[1])