import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Student Performance | Gerald", layout="wide")

# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv('dataset/student-mat.csv', sep=';')

df = load_data()

# Load Models
@st.cache_resource
def load_models():
    try:
        clf = joblib.load('model/classifier.pkl')
        reg = joblib.load('model/regressor.pkl')
        return clf, reg, True
    except:
        return None, None, False

clf, reg, model_ready = load_models()

# Sidebar
st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio("Pilih Halaman", 
    ["🏠 Home", "📊 Dataset Overview", "🔮 Prediction", "📈 Visualization", "🔬 Clustering", "ℹ️ About"])

# ==================== HOME ====================
if page == "🏠 Home":
    st.title("🎓 Prediksi dan Analisis Performa Siswa Sekolah Menengah")
    st.subheader("Menggunakan Teknik Data Mining (CRISP-DM)")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Siswa", len(df))
        st.metric("Akurasi Model", "92.41%")
    with col2:
        st.metric("Anggota", "Gerald Hizkia Sumurung")
        st.metric("NIM", "23051214224")
    
    if model_ready:
        st.success("✅ Model Classification & Regression sudah aktif!")
    else:
        st.error("❌ Model belum berhasil dimuat.")

# ==================== DATASET OVERVIEW ====================
elif page == "📊 Dataset Overview":
    st.title("📊 Dataset Overview")
    st.write("**Student Performance (Matematika)** - UCI Repository")
    st.dataframe(df.head(), use_container_width=True)
    st.subheader("Statistik Deskriptif")
    st.dataframe(df.describe(), use_container_width=True)

# ==================== PREDICTION ====================
elif page == "🔮 Prediction":
    st.title("🔮 Prediction & Analysis")
    
    tab1, tab2 = st.tabs(["Classification (Pass/Fail)", "Regression (Nilai G3)"])
    
    with tab1:
        st.subheader("Prediksi Lulus / Tidak Lulus")
        age = st.slider("Usia", 15, 22, 17)
        studytime = st.slider("Waktu Belajar (jam/minggu)", 1, 4, 2)
        failures = st.slider("Kegagalan Sebelumnya", 0, 3, 0)
        absences = st.slider("Absensi", 0, 93, 4)
        G1 = st.slider("Nilai G1", 0, 20, 12)
        G2 = st.slider("Nilai G2", 0, 20, 13)
        gender = st.selectbox("Jenis Kelamin", ["F", "M"])
        
        if st.button("🚀 Prediksi Pass/Fail", type="primary"):
            if model_ready:
                sex = 0 if gender == "F" else 1
                input_data = pd.DataFrame([[age, sex, studytime, failures, absences, G1, G2, 3, 3, 3, 4]],
                                        columns=['age','sex','studytime','failures','absences','G1','G2',
                                                 'freetime','goout','health','famrel'])
                pred = clf.predict(input_data)[0]
                prob = clf.predict_proba(input_data)[0][1]
                
                if pred == 1:
                    st.success(f"✅ **LULUS** (Probabilitas: {prob:.2%})")
                else:
                    st.error(f"❌ **TIDAK LULUS** (Probabilitas: {prob:.2%})")
            else:
                st.error("Model belum siap.")

    with tab2:
        st.subheader("Prediksi Nilai Akhir (G3)")
        G1 = st.slider("Nilai G1", 0, 20, 12, key="reg_g1")
        G2 = st.slider("Nilai G2", 0, 20, 13, key="reg_g2")
        absences = st.slider("Absensi", 0, 93, 4, key="reg_abs")
        studytime = st.slider("Waktu Belajar", 1, 4, 2, key="reg_study")
        
        if st.button("Prediksi Nilai G3"):
            if model_ready:
                input_data = pd.DataFrame([[17, 1, studytime, 0, absences, G1, G2, 3, 3, 3, 4]],
                                        columns=['age','sex','studytime','failures','absences','G1','G2',
                                                 'freetime','goout','health','famrel'])
                prediksi = reg.predict(input_data)[0]
                st.success(f"**Nilai Akhir Prediksi: {prediksi:.1f} / 20**")
            else:
                st.error("Model belum siap.")

# ==================== VISUALIZATION ====================
elif page == "📈 Visualization":
    st.title("📈 Visualisasi Data")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x='G3', title="Distribusi Nilai Akhir G3")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.box(df, x='sex', y='G3', title="Nilai Akhir berdasarkan Gender")
        st.plotly_chart(fig2, use_container_width=True)

# ==================== CLUSTERING ====================
elif page == "🔬 Clustering":
    st.title("🔬 Clustering Analysis (K-Means)")
    st.write("Segmentasi Siswa berdasarkan perilaku belajar dan performa")
    
    cluster_features = ['age', 'studytime', 'failures', 'absences', 'G1', 'G2', 
                       'freetime', 'goout', 'health', 'famrel']
    
    X_cluster = df[cluster_features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Jumlah Siswa per Cluster")
        st.bar_chart(df['cluster'].value_counts())
    with col2:
        st.subheader("Rata-rata Nilai G3 per Cluster")
        cluster_mean = df.groupby('cluster')['G3'].mean()
        st.bar_chart(cluster_mean)
    
    st.subheader("Visualisasi Cluster")
    fig = px.scatter(df, x='G2', y='G1', color='cluster', 
                    title="Clustering Siswa berdasarkan Nilai G1 dan G2",
                    labels={'cluster': 'Cluster'})
    st.plotly_chart(fig, use_container_width=True)

# ==================== ABOUT ====================
elif page == "ℹ️ About":
    st.title("ℹ️ About Project")
    st.write("**Framework:** CRISP-DM")
    st.write("**Metode Data Mining yang Digunakan:**")
    st.write("- **Classification** (Random Forest) → Akurasi **92.41%**")
    st.write("- **Regression** (Random Forest) → RMSE **1.74** | R² **0.85**")
    st.write("- **Clustering** (K-Means) → 3 Segmentasi Siswa")
    st.write("**Dataset:** Student Performance UCI Machine Learning Repository")
    st.write("**Tujuan:** Membantu memprediksi dan menganalisis faktor yang mempengaruhi performa siswa agar dapat dilakukan intervensi dini.")