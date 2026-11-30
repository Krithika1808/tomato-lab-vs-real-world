"""Extract penultimate-layer (global-pooled) features from ImageNet-pretrained ONNX backbones.
Usage: python extract.py <model_key> ; writes feats/<key>_<dataset>.npz"""
import sys, os, glob, time, numpy as np, onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__)); from onnx_feat import add_output

ROOT = "/home/claude/tomato"
M = {
    "mobilenetv2": ("models/mobilenetv2-12.onnx", "464", "nchw_imagenet"),
    "resnet50v2": ("models/resnet50-v2-7.onnx", "resnetv24_pool1_fwd", "nchw_imagenet"),
    "densenet121": ("models/densenet-12.onnx", "pool5_1", "nchw_imagenet"),
    "efficientnetlite4": ("models/efficientnet-lite4-11.onnx", "efficientnet-lite4/model/head/Squeeze:0", "nhwc_127"),
}
PV = {"Tomato___Bacterial_spot": "Bacterial spot", "Tomato___Early_blight": "Early blight", "Tomato___Late_blight": "Late blight",
      "Tomato___Leaf_Mold": "Leaf mould", "Tomato___Septoria_leaf_spot": "Septoria leaf spot",
      "Tomato___Spider_mites Two-spotted_spider_mite": "Two-spotted spider mite", "Tomato___Target_Spot": "Target spot",
      "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl virus", "Tomato___Tomato_mosaic_virus": "Mosaic virus", "Tomato___healthy": "Healthy"}
PD = {"Tomato leaf bacterial spot": "Bacterial spot", "Tomato Early blight leaf": "Early blight", "Tomato leaf late blight": "Late blight",
      "Tomato mold leaf": "Leaf mould", "Tomato Septoria leaf spot": "Septoria leaf spot", "Tomato two spotted spider mites leaf": "Two-spotted spider mite",
      "Tomato leaf yellow virus": "Yellow leaf curl virus", "Tomato leaf mosaic virus": "Mosaic virus", "Tomato leaf": "Healthy"}


def listing():
    pv = [(p, lab) for d, lab in PV.items() for p in sorted(glob.glob(f"{ROOT}/pv/raw/color/{d}/*")) if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    pd_ = [(p, lab, split) for split in ("train", "test") for d, lab in PD.items() for p in sorted(glob.glob(f"{ROOT}/plantdoc/{split}/{d}/*")) if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    return pv, pd_


def load(p, mode):
    im = Image.open(p).convert("RGB"); w, h = im.size; s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
    w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2; im = im.crop((l, t, l + 224, t + 224))
    a = np.asarray(im, dtype=np.float32)
    if mode == "nhwc_127": return (a - 127.0) / 128.0
    a = (a / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)


def run(key):
    path, node, mode = M[key]
    b = add_output(open(f"{ROOT}/{path}", "rb").read(), node)
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    sess = ort.InferenceSession(b, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name; fixed1 = sess.get_inputs()[0].shape[0] == 1
    pv, pd_ = listing(); os.makedirs(f"{ROOT}/feats", exist_ok=True)
    for name, items in (("plantvillage", pv), ("plantdoc", pd_)):
        X = []; t = time.time(); bs = 1 if fixed1 else 32
        for i in range(0, len(items), bs):
            batch = np.stack([load(it[0], mode) for it in items[i:i + bs]])
            f = sess.run([node], {inp: batch})[0]
            X.append(f.reshape(len(batch), -1))
            if i % 2000 < bs: print(key, name, i, f"{time.time() - t:.0f}s", flush=True)
        X = np.concatenate(X).astype(np.float32)
        np.savez_compressed(f"{ROOT}/feats/{key}_{name}.npz", X=X, y=np.array([it[1] for it in items]), path=np.array([os.path.relpath(it[0], ROOT) for it in items]),
                            split=np.array([it[2] if len(it) > 2 else "" for it in items]))
        print(key, name, X.shape, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
