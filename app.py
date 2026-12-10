import streamlit as st
import os
import cv2
import numpy as np

from huggingface_hub import hf_hub_download

from ultralytics import YOLO
from ultralytics.utils.plotting import colors

os.environ["KERAS_BACKEND"] = "tensorflow"

import tensorflow as tf
import keras

from keras.models import load_model, Model


# ==========================================
# 1. 網頁設定
# ==========================================

st.set_page_config(
    page_title="Blood Cell Detection System",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Blood Cell Detection System")

st.markdown("YOLOv8 + VGG16 + Grad-CAM")

st.write(
    "上傳血液抹片圖片，自動偵測白血球並進行分類與視覺化分析。"
)


# ==========================================
# 2. 模型設定
# ==========================================

class_names = [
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


# ==========================================
# 3. 載入模型
# ==========================================

@st.cache_resource
def load_all_models():

    # YOLOv8
    yolo_model = YOLO("best.pt")

    # Hugging Face Repository
    repo_id = "iamnotgoodatcoding/finalbonusweb"

    # 下載 Keras 模型
    keras_path = hf_hub_download(
        repo_id=repo_id,
        filename="best_wbc_vgg16_feature.keras",
        repo_type="model"
    )

    # 載入 Keras 模型
    keras_model = load_model(
        keras_path,
        compile=False
    )

    # ======================================
    # 建立 Grad-CAM Model
    # ======================================

    vgg_model = keras_model.get_layer("vgg16")

    # 取得 VGG16 前面的輸入
    x = keras_model.get_layer("sequential").output

    conv_outputs = None

    # 重新建立 VGG16 的計算流程
    for layer in vgg_model.layers:

        if isinstance(layer, keras.layers.InputLayer):
            continue

        x = layer(x)

        if layer.name == "block5_conv3":
            conv_outputs = x

    if conv_outputs is None:
        raise ValueError("找不到 VGG16 的 block5_conv3")

    # ======================================
    # 接回原本分類層
    # ======================================

    x = keras_model.get_layer(
        "global_average_pooling2d"
    )(x)

    x = keras_model.get_layer("dense")(x)

    x = keras_model.get_layer("dropout")(x)

    predictions = keras_model.get_layer("dense_1")(x)

    # 建立 Grad-CAM Model
    grad_model = Model(
        inputs=keras_model.input,
        outputs=[
            conv_outputs,
            predictions
        ]
    )

    return yolo_model, keras_model, grad_model


# 載入所有模型
with st.spinner("正在載入 AI 模型..."):

    yolo_model, keras_model, grad_model = load_all_models()

st.success("AI 模型載入完成！")


# ==========================================
# 4. Grad-CAM 計算
# ==========================================

def make_gradcam_heatmap(img_array):

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            img_array,
            training=False
        )

        target_class = tf.argmax(
            predictions[0]
        )

        class_score = predictions[:, target_class]

    grads = tape.gradient(
        class_score,
        conv_outputs
    )

    if grads is None:
        raise ValueError("Grad-CAM 梯度為 None")

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(1, 2)
    )

    conv_outputs = conv_outputs[0]

    pooled_grads = pooled_grads[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy(), predictions.numpy()[0]


# ==========================================
# 5. Grad-CAM 疊加
# ==========================================

def overlay_gradcam(original_image, heatmap, alpha=0.4):

    h, w = original_image.shape[:2]

    heatmap = cv2.resize(
        heatmap,
        (w, h)
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_image.astype(np.uint8),
        1 - alpha,
        heatmap_color,
        alpha,
        0
    )

    return overlay


# ==========================================
# 6. VGG16 分類
# ==========================================

def classify_wbc(crop_rgb):

    # Resize 成 224 x 224
    resized = cv2.resize(
        crop_rgb,
        IMG_SIZE
    )

    # 增加 Batch Dimension
    # 注意：不除以 255
    img_array = np.expand_dims(
        resized.astype(np.float32),
        axis=0
    )

    # Grad-CAM 同時取得分類結果
    heatmap, predictions = make_gradcam_heatmap(
        img_array
    )

    # 取得預測類別
    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_name = class_names[predicted_index]

    # 判斷模型輸出是機率還是 logits
    if (
        np.all(predictions >= 0)
        and np.all(predictions <= 1)
        and np.isclose(np.sum(predictions), 1.0, atol=1e-3)
    ):
        probabilities = predictions
    else:
        probabilities = tf.nn.softmax(
            predictions
        ).numpy()

    confidence = float(
        probabilities[predicted_index]
    )

    # Grad-CAM 疊加回原始 WBC
    gradcam_image = overlay_gradcam(
        crop_rgb,
        heatmap
    )

    return predicted_name, confidence, gradcam_image


# ==========================================
# 7. 上傳圖片
# ==========================================

st.divider()

st.subheader("📁 Upload Blood Smear Image")

uploaded_file = st.file_uploader(
    "請選擇血液抹片圖片",
    type=["jpg", "jpeg", "png"]
)

# 尚未上傳圖片時停止後續執行
if uploaded_file is None:

    st.info("請先上傳血液抹片圖片。")

    st.stop()


# ==========================================
# 8. 讀取圖片
# ==========================================

file_bytes = np.frombuffer(
    uploaded_file.getvalue(),
    np.uint8
)

image = cv2.imdecode(
    file_bytes,
    cv2.IMREAD_COLOR
)

if image is None:

    st.error("圖片讀取失敗！")

    st.stop()

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

height, width = image.shape[:2]

st.subheader("Original Image")

st.image(
    image_rgb,
    caption="Uploaded Blood Smear Image",
    use_container_width=True
)


# ==========================================
# 9. YOLOv8 偵測
# ==========================================

st.divider()

st.subheader("🎯 YOLOv8 Detection")

with st.spinner("正在偵測白血球..."):

    results = yolo_model.predict(
        source=image,
        conf=0.25,
        save=False,
        verbose=False
    )

result = results[0]


# ==========================================
# 10. 顯示 YOLOv8 偵測結果
# ==========================================

# 保留所有 Bounding Box
# 隱藏 YOLO 預設文字

detected_image = result.plot(
    labels=False,
    conf=False,
    boxes=True
)

if result.boxes is not None:

    for box in result.boxes:

        class_id = int(box.cls[0])

        yolo_class = str(
            yolo_model.names[class_id]
        ).strip().upper()

        # 只替 WBC 顯示文字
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

        label_y = max(
            0,
            y1 - text_h - baseline - 5
        )

        cv2.rectangle(
            detected_image,
            (x1, label_y),
            (
                x1 + text_w + 6,
                label_y + text_h + baseline + 5
            ),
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


# BGR -> RGB
detected_image = cv2.cvtColor(
    detected_image,
    cv2.COLOR_BGR2RGB
)

st.image(
    detected_image,
    caption="YOLOv8 Detection Result",
    use_container_width=True
)


# ==========================================
# 11. WBC 裁切、VGG16 分類與 Grad-CAM
# ==========================================

st.divider()

st.subheader("🧬 WBC Classification & Grad-CAM")

wbc_results = []

if result.boxes is not None:

    with st.spinner("正在進行 WBC 分類與 Grad-CAM 分析..."):

        for i, box in enumerate(result.boxes):

            class_id = int(box.cls[0])

            yolo_class = str(
                yolo_model.names[class_id]
            ).strip().upper()

            # 只處理 WBC
            if yolo_class not in WBC_CLASSES:
                continue

            # 取得 Bounding Box
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().numpy()
            )

            # 限制座標在圖片範圍內
            x1 = max(0, min(width, x1))
            y1 = max(0, min(height, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))

            # 避免無效裁切
            if x2 <= x1 or y2 <= y1:
                continue

            # ==================================
            # 裁切 WBC
            # ==================================

            crop = image[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            # BGR -> RGB
            crop_rgb = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2RGB
            )

            # ==================================
            # VGG16 分類 + Grad-CAM
            # ==================================

            predicted_name, confidence, gradcam_image = classify_wbc(
                crop_rgb
            )

            # ==================================
            # 儲存結果
            # ==================================

            wbc_results.append({

                "original": crop_rgb,

                "gradcam": gradcam_image,

                "yolo_class": yolo_class,

                "predicted_name": predicted_name,

                "confidence": confidence

            })


# ==========================================
# 12. 顯示分析結果
# ==========================================

st.metric(
    label="Total WBC Detected",
    value=len(wbc_results)
)

if len(wbc_results) == 0:

    st.warning("沒有偵測到符合條件的 WBC。")

else:

    for i, item in enumerate(wbc_results):

        with st.container(border=True):

            st.markdown(
                f"### WBC {i + 1}"
            )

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

            st.markdown(
                f"**YOLOv8 Detection:** {item['yolo_class']}"
            )

            st.markdown(
                f"**VGG16 Prediction:** {item['predicted_name']}"
            )

            st.progress(
                max(0.0, min(1.0, item["confidence"]))
            )

            st.write(
                f"Confidence: {item['confidence']:.4%}"
            )


# ==========================================
# 13. 完成
# ==========================================

st.divider()

if len(wbc_results) > 0:

    st.success("影像分析完成！")

else:

    st.warning("影像分析結束，但沒有符合條件的 WBC。")
