import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Deteksi Kematangan Pisang 🍌", layout="wide")

st.title("🍌 Deteksi Tingkat Kematangan dan Kondisi Pisang")
st.write("Unggah gambar pisang untuk menganalisis tingkat kematangan dan kondisi kulitnya.")

uploaded_file = st.file_uploader("Pilih gambar pisang", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

   
    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (400, 400))
    img = cv2.GaussianBlur(img, (5, 5), 0)
    img = cv2.bilateralFilter(img, 9, 75, 75)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    adaptive_thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_yellow = np.array([20, 80, 80])
    upper_yellow = np.array([40, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    lower_brown = np.array([0, 0, 0])
    upper_brown = np.array([30, 255, 100])
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)

    total_pixels = img.shape[0] * img.shape[1]
    yellow_ratio = np.sum(mask_yellow > 0) / total_pixels * 100
    green_ratio = np.sum(mask_green > 0) / total_pixels * 100
    brown_ratio = np.sum(mask_brown > 0) / total_pixels * 100

    if yellow_ratio > 50 and brown_ratio < 20:
        status = "Matang"
    elif green_ratio > 40:
        status = "Mentah"
    else:
        status = "Terlalu Matang"

    st.subheader(f"Tingkat Kematangan: **{status}**")
    st.progress(int(yellow_ratio))
    st.write(f"**Persentase Kuning (kematangan):** {yellow_ratio:.2f}%")
    st.write(f"**Hijau:** {green_ratio:.2f}% | **Cokelat:** {brown_ratio:.2f}%")

    
    lower_spot = np.array([10, 20, 20])
    upper_spot = np.array([30, 255, 200])
    mask_spot = cv2.inRange(hsv, lower_spot, upper_spot)

    _, mask_banana = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY)
    mask_final = cv2.bitwise_and(mask_spot, mask_banana)

    highlight = img.copy()
    highlight[mask_final > 0] = [0, 0, 255]
    spot_result = cv2.addWeighted(img, 0.7, highlight, 0.3, 0)

    spot_ratio = np.sum(mask_final > 0) / total_pixels * 100

    if spot_ratio < 5:
        condition = "Sehat"
        rec = "Pisang tampak sehat. Siap dikonsumsi 🍽️"
        color = "green"
    elif spot_ratio < 15:
        condition = "Sedikit Bercak"
        rec = "Segera konsumsi, pisang mulai matang penuh 🍌"
        color = "orange"
    else:
        condition = "Banyak Bercak"
        rec = "Pisang terlalu matang atau mulai busuk ⚠️"
        color = "red"

   
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Gambar Asli", width=280)
    with col2:
        st.image(cv2.cvtColor(spot_result, cv2.COLOR_BGR2RGB),
                 caption="Highlight Area Bercak", width=280)

   
    st.markdown(f"### Kondisi Kulit: **{condition}**")
    st.markdown(
        f"<div style='background-color:{color}; padding:12px; border-radius:8px; color:white; font-size:16px; text-align:center'>{rec}</div>",
        unsafe_allow_html=True,
    )

    with st.expander("🔍 Lihat Hasil Preprocessing"):
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                 caption="Setelah CLAHE + Filter", width=250)
        st.image(adaptive_thresh, caption="Adaptive Threshold", width=250)
