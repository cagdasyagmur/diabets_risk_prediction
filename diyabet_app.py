import json
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier

st.set_page_config(page_title="Diyabet Risk Tahmin Aracı", page_icon="🩺", layout="centered")

@st.cache_resource
def model_yukle():
    model = CatBoostClassifier()
    model.load_model("diyabet_catboost_model.cbm")
    with open("ozellik_listesi.json", "r", encoding="utf-8") as f:
        sutunlar = json.load(f)
    return model, sutunlar

model, sutunlar = model_yukle()

st.title("🩺 Diyabet Risk Tahmin Arayüzü")
st.write("Aşağıdaki sağlık ve yaşam tarzı bilgilerini girerek CatBoost modelinin tahmin ettiği diyabet olasılıklarını görebilirsiniz.")

col1, col2 = st.columns(2)

with col1:
    gen_hlth = st.selectbox("Genel Sağlık Algısı (1: Mükemmel - 5: Kötü)", options=[1, 2, 3, 4, 5], index=2)
    bmi = st.number_input("Vücut Kitle İndeksi (BMI)", min_value=10.0, max_value=60.0, value=26.5, step=0.1)
    high_bp = st.selectbox("Yüksek Tansiyon", options=[0, 1], format_func=lambda x: "Evet" if x == 1 else "Hayır")
    high_chol = st.selectbox("Yüksek Kolesterol", options=[0, 1], format_func=lambda x: "Evet" if x == 1 else "Hayır")

with col2:
    age_cat = st.slider("Yaş Kategorisi (1: 18-24 ... 13: 80+)", min_value=1, max_value=13, value=7)
    diff_walk = st.selectbox("Yürüme Güçlüğü", options=[0, 1], format_func=lambda x: "Evet" if x == 1 else "Hayır")
    sex = st.selectbox("Cinsiyet", options=[0, 1], format_func=lambda x: "Erkek" if x == 1 else "Kadın")
    income = st.slider("Gelir Kategorisi (1: En düşük - 8: En yüksek)", min_value=1, max_value=8, value=5)

if st.button("Riski Hesapla", type="primary"):
    girdi = {sutun: 0 for sutun in sutunlar}
    esleme = {
        "Genel Algısı": gen_hlth,
        "Vücut Kitle İndeksi": bmi,
        "Yüksek Tansiyon": high_bp,
        "Yüksek Kolestrol": high_chol,
        "Yaş Kategorisi": age_cat,
        "Yürüme Güçlüğü": diff_walk,
        "Cinsiyet Kodu": sex,
        "Gelir Kategorisi": income,
    }
    for k, v in esleme.items():
        if k in girdi:
            girdi[k] = v

    X_yeni = pd.DataFrame([girdi])[sutunlar]
    olasiliklar = model.predict_proba(X_yeni)[0]

    st.subheader("Tahmin Sonuçları")
    c1, c2, c3 = st.columns(3)
    c1.metric("Diyabet Yok (0)", f"%{olasiliklar[0]*100:.1f}")
    c2.metric("Prediyabet (1)", f"%{olasiliklar[1]*100:.1f}")
    c3.metric("Diyabet (2)", f"%{olasiliklar[2]*100:.1f}")

    st.progress(float(olasiliklar[2]))
    st.caption("Not: Bu araç akademik / eğitim amaçlı makine öğrenmesi prototipidir; tıbbi teşhis yerine geçmez.")