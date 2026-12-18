import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
import keras

from huggingface_hub import hf_hub_download
from keras.models import Model, load_model
from ultralytics import YOLO
from ultralytics.utils.plotting import colors


st.set_page_config(
    page_title="Blood Cell Detection System",
    page_icon="🔬",
    layout="wide"
)

st.title("Blood Cell Detection System")
st.markdown("YOLOv8 + VGG16 + Grad-CAM")
st.write("上傳血液抹片圖片，自動偵測白血球並進行分類與視覺化分析。")


CLASS_NAMES = [
    "basophil",
    "eosinophil",
    "lymphocyte",
    "monocyte",
    "neutrophil"
]

WBC_CLASSES = {
    "ABNORMAL_WBC",
    "BASOPHIL",
    "EOSINOPHIL",
    "LYMPHOCYTE",
    "MONOCYTE",
    "NEUTROPHIL"
}

IMG_SIZE = (224, 224)


@st.cache_resource
def load_all_models():
    yolo_model = YOLO("best.pt")

    keras_path = hf_hub_download(
        repo_id="iamnotgoodatcoding/finalbonusweb",
        filename="best_wbc_vgg16_feature.keras",
        repo_type="model"
    )
    keras_model = load_model(keras_path, compile=False)

    vgg_model = keras_model.get_layer("vgg16")
    x = keras_model.get_layer("sequential").output
    conv_outputs = None

    for layer in vgg_model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue

        x = layer(x)

        if layer.name == "block5_conv3":
            conv_outputs = x

    if conv_outputs is None:
        raise ValueError("找不到 VGG16 的 block5_conv3")

    x = keras_model.get_layer("global_average_pooling2d")(x)
    x = keras_model.get_layer("dense")(x)
    x = keras_model.get_layer("dropout")(x)
    predictions = keras_model.get_layer("dense_1")(x)

    grad_model = Model(
        inputs=keras_model.input,
        outputs=[conv_outputs, predictions]
    )

    return yolo_model, keras_model, grad_model


with st.spinner("正在載入模型..."):
    yolo_model, keras_model, grad_model = load_all_models()


def make_gradcam_heatmap(img_array):
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(
            img_array,
            training=False
        )
        target_class = tf.argmax(predictions[0])
        class_score = predictions[:, target_class]

    grads = tape.gradient(class_score, conv_outputs)

    if grads is None:
        raise ValueError("無法計算 Grad-CAM 梯度")

    pooled_grads = tf.reduce_mean(grads, axis=(1, 2))[0]
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy(), predictions.numpy()[0]


def overlay_gradcam(original_image, heatmap, alpha=0.4):
    height, width = original_image.shape[:2]
    heatmap = cv2.resize(heatmap, (width, height))
    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )
    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    return cv2.addWeighted(
        original_image.astype(np.uint8),
        1 - alpha,
        heatmap_color,
        alpha,
        0
    )


def classify_wbc(crop_rgb):
    resized = cv2.resize(crop_rgb, IMG_SIZE)

    # 訓練時沒有除以 255，推論時也維持原本的 0–255 範圍。
    img_array = np.expand_dims(
        resized.astype(np.float32),
        axis=0
    )

    heatmap, predictions = make_gradcam_heatmap(img_array)
    predicted_index = int(np.argmax(predictions))

    # 若模型輸出不是機率分布，轉成 softmax 機率供畫面顯示。
    if (
        np.all(predictions >= 0)
        and np.all(predictions <= 1)
        and np.isclose(np.sum(predictions), 1.0, atol=1e-3)
    ):
        probabilities = predictions
    else:
        probabilities = tf.nn.softmax(predictions).numpy()

    predicted_name = CLASS_NAMES[predicted_index]
    confidence = float(probabilities[predicted_index])
    gradcam_image = overlay_gradcam(crop_rgb, heatmap)

    return predicted_name, confidence, gradcam_image


st.divider()
st.subheader("Upload Blood Smear Image")

uploaded_file = st.file_uploader(
    "請選擇血液抹片圖片",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:
    st.info("請先上傳血液抹片圖片。")
    st.stop()

file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

if image is None:
    st.error("圖片讀取失敗，請確認檔案格式。")
    st.stop()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
height, width = image.shape[:2]

st.subheader("Original Image")
st.image(
    image_rgb,
    caption="Uploaded Blood Smear Image",
    use_container_width=True
)


st.divider()
st.subheader("YOLOv8 Detection")

with st.spinner("正在偵測白血球..."):
    results = yolo_model.predict(
        source=image,
        conf=0.25,
        save=False,
        verbose=False
    )

result = results[0]
detected_image = result.plot(
    labels=False,
    conf=False,
    boxes=True
)

if result.boxes is not None:
    for box in result.boxes:
        class_id = int(box.cls[0])
        yolo_class = str(yolo_model.names[class_id]).strip().upper()

        if yolo_class not in WBC_CLASSES:
            continue

        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].cpu().numpy()
        )

        color = colors(class_id, True)
        label = f"{yolo_class} {confidence:.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            1
        )

        label_y = max(0, y1 - text_h - baseline - 5)

        cv2.rectangle(
            detected_image,
            (x1, label_y),
            (x1 + text_w + 6, label_y + text_h + baseline + 5),
            color,
            -1
        )
        cv2.putText(
            detected_image,
            label,
            (x1 + 3, label_y + text_h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

detected_image = cv2.cvtColor(
    detected_image,
    cv2.COLOR_BGR2RGB
)

st.image(
    detected_image,
    caption="YOLOv8 Detection Result",
    use_container_width=True
)


st.divider()
st.subheader("WBC Classification & Grad-CAM")

wbc_results = []

if result.boxes is not None:
    with st.spinner("正在進行分類與 Grad-CAM 分析..."):
        for box in result.boxes:
            class_id = int(box.cls[0])
            yolo_class = str(yolo_model.names[class_id]).strip().upper()

            if yolo_class not in WBC_CLASSES:
                continue

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().numpy()
            )

            x1 = max(0, min(width, x1))
            y1 = max(0, min(height, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

            predicted_name, confidence, gradcam_image = classify_wbc(
                crop_rgb
            )

            wbc_results.append({
                "original": crop_rgb,
                "gradcam": gradcam_image,
                "yolo_class": yolo_class,
                "predicted_name": predicted_name,
                "confidence": confidence
            })


st.metric(
    label="Total WBC Detected",
    value=len(wbc_results)
)

if not wbc_results:
    st.warning("沒有偵測到符合條件的 WBC。")
else:
    for index, item in enumerate(wbc_results, start=1):
        with st.container(border=True):
            st.markdown(f"### WBC {index}")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    item["original"],
                    caption="Original WBC",
                    use_container_width=True
                )

            with col2:
                st.image(
                    item["gradcam"],
                    caption="Grad-CAM Overlay",
                    use_container_width=True
                )

            st.write(f"YOLOv8 Detection: {item['yolo_class']}")
            st.write(f"VGG16 Prediction: {item['predicted_name']}")
            st.progress(item["confidence"])
            st.write(f"Confidence: {item['confidence']:.2%}")


st.divider()

if wbc_results:
    st.success("影像分析完成！")
else:
    st.info("分析結束，沒有符合條件的 WBC。")
