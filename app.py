import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.base import BaseEstimator, TransformerMixin

# ==============================================================================
# 1. 核心类定义（必须与训练代码完全一致）
# ==============================================================================

class BAMITAImputer(BaseEstimator, TransformerMixin):
    def __init__(self, rank=12, n_iter=25, seed=42):
        self.rank, self.n_iter, self.seed = rank, n_iter, seed
    def fit(self, X, y=None):
        Xn = np.array(X, dtype=float)
        self.col_med_ = np.nanmedian(Xn, axis=0)
        self.col_min_ = np.nanmin(Xn, axis=0)
        self.col_max_ = np.nanmax(Xn, axis=0)
        return self
    def transform(self, X, y=None):
        Xn = np.array(X, dtype=float).copy()
        # 核心修复：确保输入列数与训练时一致
        if Xn.shape[1] != len(self.col_med_):
             raise ValueError(f"输入特征数({Xn.shape[1]})与训练时({len(self.col_med_)})不匹配")
        mask = np.isnan(Xn)
        rng = np.random.default_rng(self.seed)
        X_fill = np.where(mask, self.col_med_, Xn)
        for i in range(self.n_iter):
            U, S, Vt = np.linalg.svd(X_fill, full_matrices=False)
            k = min(self.rank, len(S))
            X_lr = (U[:, :k] * S[:k]) @ Vt[:k, :]
            X_fill = np.where(mask, X_lr, Xn)
        return np.clip(X_fill, self.col_min_, self.col_max_)

class TrainFitPreprocessor:
    def __init__(self): pass

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        df = X.copy()
        
        # --- 自动补齐缺失列 (解决 "not in index" 报错) ---
        for col in self.num_cols_:
            if col not in df.columns: df[col] = np.nan
        for col in self.bool_cols_:
            if col not in df.columns: df[col] = np.nan

        # 1. 3-sigma 处理
        for col, (lo, hi) in self.sigma_bounds_.items():
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
            
        # 2. BAMITA 插补 (按训练时的列顺序)
        df[self.num_cols_] = self.bamita_.transform(df[self.num_cols_])
        
        # 3. 随机填充分类变量
        for col, pool in self.cat_pools_.items():
            nan_mask = df[col].isna()
            if nan_mask.any():
                df.loc[nan_mask, col] = self.rng_.choice(pool, nan_mask.sum(), replace=True)
                
        # 4. 中位数再兜底
        df = df.fillna(df.median(numeric_only=True))
        
        # 5. 特征工程
        if "CR" in df.columns and "NTPROBNP" in df.columns:
            df["creatinine_bnp_comb"] = df["CR"] * np.log1p(df["NTPROBNP"].clip(lower=0))
        if "SBP" in df.columns and "DBP" in df.columns:
            df["blood_pressure_perfusion_comb"] = df["SBP"] - 1.5 * df["DBP"]
        if "AGE" in df.columns and "LVEF" in df.columns:
            df["age_lvef_vulnerability_comb"] = (df["AGE"] * (100 - df["LVEF"].clip(0, 100)) / 100)
        if "K" in df.columns and "NA" in df.columns:
            df["electrolyte_risk_comb"] = (np.abs(df["K"] - 4.0) + np.abs(df["NA"] - 140) / 10)
            
        # 6. 标准化
        df[self.scale_cols_] = self.scaler_.transform(df[self.scale_cols_])
        
        # 7. 对齐输出列
        return df[self.feat_cols_out_]

# ==============================================================================
# 2. 网页 UI
# ==============================================================================

st.set_page_config(page_title="心衰风险预测", layout="centered")
st.title("🏥 心衰死亡风险预测系统")

@st.cache_resource
def load_assets():
    base_path = os.path.dirname(os.path.abspath(__file__))
    # 这里必须用 joblib 加载你训练出的对象
    prep = joblib.load(os.path.join(base_path, "preprocessor.pkl"))
    model = joblib.load(os.path.join(base_path, "stacking_model.pkl"))
    golden = joblib.load(os.path.join(base_path, "golden_features.pkl"))
    return prep, model, golden

try:
    prep, model, golden = load_assets()
    
    st.info("请输入已知指标，其他缺失指标将由 BAMITA 算法自动插补预测。")
    
    with st.form("main_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("年龄 (AGE)", 20, 100, 65)
            sex = st.selectbox("性别 (SEX)", [0, 1], format_func=lambda x: "男" if x==0 else "女")
            sbp = st.number_input("收缩压 (SBP)", 60, 220, 120)
            dbp = st.number_input("舒张压 (DBP)", 40, 150, 80)
            cr = st.number_input("肌酐 (CR)", 20.0, 800.0, 90.0)
            ntprobnp = st.number_input("NT-proBNP", 0.0, 50000.0, 1000.0)
        with col2:
            lvef = st.number_input("射血分数 (LVEF %)", 5, 85, 45)
            hb = st.number_input("血红蛋白 (HB)", 30, 200, 120)
            k = st.number_input("血钾 (K)", 2.0, 8.0, 4.0)
            na = st.number_input("血钠 (NA)", 100.0, 160.0, 140.0)
            nyha = st.selectbox("NYHA分级", [1, 2, 3, 4], index=2)
            smoking = st.selectbox("吸烟史", [0, 1], format_func=lambda x: "无" if x==0 else "有")

        submit = st.form_submit_button("🚀 开始评估", type="primary")

    if submit:
        # 构造输入
        raw_input = pd.DataFrame([{
            "AGE": age, "SEX": sex, "SBP": sbp, "DBP": dbp, "CR": cr,
            "NTPROBNP": ntprobnp, "LVEF": lvef, "HB": hb, "K": k, 
            "NA": na, "NYHA": nyha, "SMOKINGHIS": smoking
        }])
        
        # 运行鲁棒的预处理
        X_proc = prep.transform(raw_input)
        X_final = X_proc[golden]
        
        # 预测
        prob = model.predict_proba(X_final)[0, 1]
        
        st.divider()
        st.write(f"### 预测死亡风险: **{prob:.2%}**")
        if prob > 0.5:
            st.error("结论：高死亡风险，需重点关注。")
        else:
            st.success("结论：风险在可控范围内。")

except Exception as e:
    st.error(f"发生错误: {e}")