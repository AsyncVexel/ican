import streamlit as st
from PIL import Image
import pandas as pd

from utils import (
    VEHICLE_CLASSES,
    load_model,
    detect_vehicles,
    summarize_detections,
)

st.set_page_config(
    page_title="Penghitung Kendaraan",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 Deteksi dan Penghitung Kendaraan")
st.write(
    "Unggah gambar jalan raya untuk mendeteksi kendaraan, melihat kotak pembatas, "
    "dan menghitung jumlah kendaraan pada setiap kelas."
)

with st.sidebar:
    st.header("Pengaturan deteksi")
    confidence = st.slider(
        "Ambang kepercayaan (confidence)",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Deteksi dengan skor di bawah nilai ini akan diabaikan.",
    )
    image_size = st.select_slider(
        "Ukuran inferensi",
        options=[320, 480, 640, 800, 960],
        value=640,
        help="Ukuran lebih besar dapat membantu objek kecil, tetapi proses lebih lambat.",
    )
    st.caption("Kelas yang dihitung: " + ", ".join(VEHICLE_CLASSES))

@st.cache_resource(show_spinner="Memuat model YOLO...")
def get_detector():
    # Model akan dimuat satu kali dan digunakan kembali selama sesi aplikasi.
    return load_model()

uploaded_file = st.file_uploader(
    "Pilih gambar jalan raya",
    type=["jpg", "jpeg", "png", "webp"],
    help="Format yang didukung: JPG, JPEG, PNG, dan WEBP.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Gambar tidak dapat dibaca. Pastikan file gambar valid. Detail: {exc}")
        st.stop()

    st.subheader("Gambar yang diunggah")
    st.image(image, caption="Gambar asli", use_container_width=True)

    if st.button("Mulai deteksi", type="primary", use_container_width=True):
        try:
            model = get_detector()
            with st.spinner("Menganalisis gambar..."):
                annotated_image, detections = detect_vehicles(
                    model=model,
                    image=image,
                    confidence=confidence,
                    image_size=image_size,
                )
                summary = summarize_detections(detections)

            st.success("Deteksi selesai.")
            left, right = st.columns(2)
            with left:
                st.subheader("Gambar asli")
                st.image(image, use_container_width=True)
            with right:
                st.subheader("Hasil deteksi")
                st.image(annotated_image, use_container_width=True)

            st.subheader("Ringkasan jumlah kendaraan")
            total = len(detections)
            st.metric("Total kendaraan terdeteksi", total)

            summary_df = pd.DataFrame(
                [{"Kelas kendaraan": name, "Jumlah": count}
                 for name, count in summary.items()]
            )
            st.dataframe(summary_df, hide_index=True, use_container_width=True)

            st.subheader("Detail skor kepercayaan")
            if detections:
                detail_df = pd.DataFrame([
                    {
                        "No.": index + 1,
                        "Kelas": item["class_name"],
                        "Confidence": round(item["confidence"], 4),
                        "Confidence (%)": f'{item["confidence"] * 100:.1f}%',
                        "Kotak (x1, y1, x2, y2)": str(item["box"]),
                    }
                    for index, item in enumerate(detections)
                ])
                st.dataframe(detail_df, hide_index=True, use_container_width=True)
                st.download_button(
                    "Unduh detail deteksi (CSV)",
                    data=detail_df.to_csv(index=False).encode("utf-8"),
                    file_name="detail_deteksi_kendaraan.csv",
                    mime="text/csv",
                )
            else:
                st.info(
                    "Tidak ada kendaraan dari kelas yang didukung yang melewati "
                    "ambang confidence. Coba turunkan ambang confidence."
                )

        except Exception as exc:
            st.error(f"Terjadi kesalahan saat menjalankan deteksi: {exc}")
            st.info(
                "Periksa koneksi saat pertama kali model diunduh, ketersediaan "
                "memori, dan versi dependensi."
            )
else:
    st.info("Unggah gambar untuk memulai. Model akan dimuat saat deteksi pertama dijalankan.")

st.divider()
st.caption(
    "Model: YOLOv8n pralatih COCO. Inferensi dilakukan secara lokal di lingkungan "
    "tempat aplikasi berjalan; aplikasi ini tidak mengirim gambar ke layanan API."
)
