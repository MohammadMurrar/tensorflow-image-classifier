import argparse, json
import numpy as np
from PIL import Image
import tensorflow as tf
import tensorflow_hub as hub

IMG_SIZE = 224

# ---------- Utils ----------
def process_image(image):
    """Accept PIL or NumPy, return (224,224,3) float32 in [0,1] as NumPy."""
    if not isinstance(image, np.ndarray):
        image = np.asarray(image)
    if image.ndim == 2:             # grayscale -> RGB
        image = np.stack([image]*3, axis=-1)
    if image.shape[-1] == 4:        # RGBA -> RGB
        image = image[..., :3]

    t = tf.convert_to_tensor(image, dtype=tf.float32)
    t = tf.image.resize(t, (IMG_SIZE, IMG_SIZE))
    t = t / 255.0
    return t.numpy()

def load_label_map(json_path):
    if not json_path:
        return None
    with open(json_path, "r") as f:
        mapping = json.load(f)  # keys "1".."102"
    return lambda zero_based_id: mapping.get(str(zero_based_id + 1), str(zero_based_id))

def predict(image_path, model, top_k=1):
    """Return (probs, class_ids) where class_ids are 0-based integers."""
    img = Image.open(image_path).convert('RGB')
    arr = process_image(img)
    batch = np.expand_dims(arr, 0)                  # (1,224,224,3)
    preds = model.predict(batch, verbose=0)[0]      # (num_classes,)
    topk_idx = preds.argsort()[-top_k:][::-1]
    topk_probs = preds[topk_idx].tolist()
    topk_classes = topk_idx.tolist()
    return topk_probs, topk_classes

# ---------- CLI ----------
def main():
    p = argparse.ArgumentParser(description="Flower image classifier (TensorFlow)")
    p.add_argument("image_path", help="Path to input image")
    p.add_argument("model_path", help="Path to saved Keras model (.h5)")
    p.add_argument("--top_k", type=int, default=1, help="Top-K most likely classes")
    p.add_argument("--category_names", type=str, default=None,
                   help="Path to JSON mapping (label_map.json)")
    args = p.parse_args()

    # Load model (include TF-Hub custom object)
    model = tf.keras.models.load_model(
        args.model_path,
        custom_objects={"KerasLayer": hub.KerasLayer}
    )

    probs, classes = predict(args.image_path, model, top_k=args.top_k)

    name_fn = load_label_map(args.category_names)
    if name_fn:
        names = [name_fn(i) for i in classes]
        for p, cid, name in zip(probs, classes, names):
            print(f"{name:30s} (class {cid}) : {p:.4f}")
    else:
        for p, cid in zip(probs, classes):
            print(f"class {cid} : {p:.4f}")

if __name__ == "__main__":
    main()

