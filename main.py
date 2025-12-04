import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import koreanize_matplotlib # 한글 폰트 설정을 위해 필요

# --- 1. 전역 설정 ---
koreanize_matplotlib.install() # Streamlit에서도 한글 사용 가능하도록 설정
st.set_page_config(
    page_title="지진 쓰나미 예측 웹 앱",
    layout="wide"
)

# --- 2. 데이터 로드 및 모델 학습 (캐싱) ---
# st.cache_data를 사용하여 데이터를 한 번만 로드하도록 최적화
@st.cache_data
def load_data():
    # 실제 데이터 파일 경로를 사용해야 합니다. (예: "earthquake_data_tsunami.csv")
    # 예시를 위해 더미 데이터를 사용하거나, 실제 데이터를 로드해야 함
    try:
        df = pd.read_csv("earthquake_data_tsunami.csv")
        return df
    except FileNotFoundError:
        st.error("🚨 'earthquake_data_tsunami.csv' 파일을 찾을 수 없습니다. 파일을 같은 경로에 넣어주세요.")
        return None

# st.cache_resource를 사용하여 모델 학습을 한 번만 수행하도록 최적화
@st.cache_resource
def train_model(df):
    if df is None:
        return None, None
    
    # STEP 3. 필요한 열 선택
    X = df[["magnitude", "depth", "latitude", "longitude"]]   # 입력 변수
    y = df["tsunami"]  
    
    # STEP 4. 학습/테스트 데이터 분리
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # STEP 5. 모델 학습
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    return model, X

# --- 3. Streamlit UI 구성 ---

st.title("🌊 지진 쓰나미 발생 예측기")
st.markdown("---")

df = load_data()
model, X_columns = train_model(df)

if df is not None and model is not None:
    
    # --- 사이드바: 사용자 입력 받기 ---
    st.sidebar.header("🗺️ 지진 발생 정보 입력")
    
    # 입력 필드 정의
    magnitude = st.sidebar.slider("규모 (Magnitude)", min_value=0.0, max_value=10.0, value=6.5, step=0.1)
    depth = st.sidebar.slider("깊이 (Depth, km)", min_value=0.0, max_value=700.0, value=50.0, step=1.0)
    latitude = st.sidebar.slider("위도 (Latitude)", min_value=-90.0, max_value=90.0, value=35.0, step=0.01)
    longitude = st.sidebar.slider("경도 (Longitude)", min_value=-180.0, max_value=180.0, value=140.0, step=0.01)

    # 예측 버튼
    predict_button = st.sidebar.button("🚨 쓰나미 예측 실행")

    # --- 메인 영역: 예측 결과 및 분석 ---
    
    st.header("1. 예측 결과")
    
    if predict_button:
        # 사용자 입력 데이터를 DataFrame 형태로 준비
        input_data = pd.DataFrame({
            "magnitude": [magnitude],
            "depth": [depth],
            "latitude": [latitude],
            "longitude": [longitude]
        })
        
        # 예측
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]

        st.subheader("예측 결과:")
        
        # 결과 시각화 및 출력
        if prediction == 1:
            st.error(f"🔴 **쓰나미 발생 예측!** (확률: **{prediction_proba[1]*100:.2f}%**)")
        else:
            st.success(f"🟢 **쓰나미 발생하지 않을 것으로 예측.** (쓰나미 아닐 확률: **{prediction_proba[0]*100:.2f}%**)")
            
        st.markdown("---")
        st.subheader("입력 정보 확인")
        st.dataframe(input_data, use_container_width=True)

    
    st.header("2. 모델 분석 정보")
    
    # --- 2-1. 중요 변수 시각화 ---
    st.subheader("특성 중요도 (Feature Importance)")
    importances = model.feature_importances_
    feature_names = X_columns.columns
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(feature_names, importances, color='skyblue')
    ax.set_title("Feature Importance (특성이 쓰나미 예측에 미치는 영향)")
    ax.set_ylabel("중요도")
    st.pyplot(fig)
    

    # --- 2-2. 모델 성능 지표 (참고용) ---
    st.subheader("모델 성능 지표 (학습 데이터셋 기준)")
    st.markdown("*이는 학습에 사용된 전체 데이터셋의 20%를 테스트 데이터로 사용했을 때의 지표입니다.*")
    
    # 재평가 (Streamlit에서 모델 평가 지표 보여주기 위해)
    _, X_test, _, y_test = train_test_split(df[["magnitude", "depth", "latitude", "longitude"]], 
                                          df["tsunami"], test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(label="전체 정확도 (Accuracy)", value=f"{accuracy_score(y_test, y_pred):.4f}")
        st.text("분류 리포트:")
        st.code(classification_report(y_test, y_pred))
        
    with col2:
        st.text("혼동 행렬:")
        # 혼동 행렬 시각화
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots()
        ax_cm.matshow(cm, cmap=plt.cm.Blues)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax_cm.text(x=j, y=i, s=cm[i, j], va='center', ha='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(['No Tsunami (0)', 'Tsunami (1)'])
        ax_cm.set_yticklabels(['Actual No Tsunami (0)', 'Actual Tsunami (1)'])
        ax_cm.set_xlabel('Predicted label')
        ax_cm.set_ylabel('True label')
        ax_cm.set_title("Confusion Matrix")
        st.pyplot(fig_cm)
