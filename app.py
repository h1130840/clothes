import streamlit as st
import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. AI 核心：特徵萃取模型（自動下載，不用管它）
# ==========================================
@st.cache_resource
def load_ai_model():
    weights = models.ResNet50_Weights.DEFAULT
    base_model = models.resnet50(weights=weights)
    base_model.eval()
    # 拔掉最後一層，留下萃取特徵的功能
    feature_layer = nn.Sequential(*list(base_model.children())[:-1])
    # 圖片標準化預處理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return feature_layer, transform

feature_layer, transform = load_ai_model()

def extract_features(pil_image):
    img = pil_image.convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        features = feature_layer(tensor)
    return features.flatten().numpy()

# ==========================================
# 2. 模擬的服飾風格標籤資料庫
# ==========================================
MOCK_TAGS = {
    "jacket": ["外套", "保暖", "休閒風格", "冬季流行"],
    "shirt": ["襯衫", "商務正式", "純棉", "俐落線條"],
    "jeans": ["丹寧", "牛仔褲", "百搭", "街頭美式"],
    "dress": ["洋裝", "優雅", "約會首選", "修飾身形"],
    "default": ["休閒", "舒適", "百搭單品"]
}

def get_tags(filename):
    for key, tags in MOCK_TAGS.items():
        if key in filename.lower(): return tags
    return MOCK_TAGS["default"]

# ==========================================
# 3. Streamlit 網頁介面設計
# ==========================================
st.set_page_config(page_title="服飾檢索系統", layout="wide")
st.title("🛍️ 電商百寶箱：服飾自動標籤與相似風格檢索")

# 自動在同目錄建立 data 資料夾
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# 掃描並建立圖庫索引
valid_exts = (".jpg", ".jpeg", ".png", ".webp")
gallery_paths = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.lower().endswith(valid_exts)]

gallery_features = []
final_paths = []
for path in gallery_paths:
    try:
        feat = extract_features(Image.open(path))
        gallery_features.append(feat)
        final_paths.append(path)
    except:
        continue
gallery_features = np.array(gallery_features) if gallery_features else None

# 畫面左右分欄
col1, col2 = st.columns([1, 2])

with col1:
    st.header("1. 上傳服飾照片")
    uploaded_file = st.file_uploader("選擇圖片...", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_file is not None:
        query_img = Image.open(uploaded_file)
        st.image(query_img, caption="您上傳的照片", use_container_width=True)
        with st.spinner("AI 正在解析..."):
            query_feature = extract_features(query_img)

with col2:
    st.header("2. AI 辨識與風格檢索結果")
    if uploaded_file is not None:
        # 展示標籤
        st.subheader("🏷️ 自動風格標籤")
        tags = get_tags(uploaded_file.name)
        tag_html = "".join([f"<span style='background-color:#E8F0FE; color:#1A73E8; padding:6px 12px; margin-right:8px; border-radius:16px; font-weight:bold;'>#{t}</span>" for t in tags])
        st.markdown(tag_html, unsafe_allow_html=True)
        st.write("---")
        
        # 展示以圖搜圖
        st.subheader("🔍 圖庫相似風格推薦 (Top 3)")
        if gallery_features is None or len(gallery_features) == 0:
            st.warning(f"請先在電腦的 `{DATA_DIR}/` 資料夾中放幾張衣服照片當作庫存喔！")
        else:
            distances = cosine_similarity(query_feature.reshape(1, -1), gallery_features)[0]
            top_k_idx = np.argsort(distances)[::-1][:3]
            res_cols = st.columns(3)
            for i, idx in enumerate(top_k_idx):
                with res_cols[i]:
                    st.image(Image.open(final_paths[idx]), use_container_width=True)
                    st.metric(label=f"推薦順位 {i+1}", value=f"{distances[idx]*100:.2f}% 相似")
                    st.caption(f"標籤: {', '.join(get_tags(os.path.basename(final_paths[idx])))}")
    else:
        st.info("請在左側上傳圖片啟動系統。")
