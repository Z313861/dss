import streamlit as st
import numpy as np
import pandas as pd
import altair as alt
import gradio as gr
import torch
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from transformers import pipeline,AutoModelForCausalLM,AutoTokenizer

def load_data(file_path):
    df = pd.read_csv(file_path)
    df=df.dropna()
    df['promotion']=df['promotion'].map({'yes':1,'no':0})
    return df

def train_prediction_model(df):
    X=df[['month','promotion','advertising_cost']]
    y=df['sales']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print(f"预测模型MSE:{mse:2f}")
    return model

def predict_sales(model,input_features):
    input_df=pd.DataFrame([input_features])
    prediction=model.predict(input_df)[0]
    return prediction

def load_llm():
    model_id="mistralai/Mistral-7B-v0.1"
    tokenizer=AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id,torch_dtype=torch.float16,device_map="auto")
    llm_pipeline=pipeline("text-generation",model=model,tokenizer=tokenizer)
    return llm_pipeline

def generate_advice(sales_prediction,input_features):
    llm_pipeline=load_llm()
    prompt=f"""基于以下信息，为销售决策提供建议:
        -预测销售额:{sales_prediction:.2f}元
        -输入特征:月份={input_features['month']},是否促销={input_features['promotion']},广告成本={input_features['advertising_cost']}元
        情分析预测结果，并给出至少3条具体的业务决策建议（如销售策略、广告投放、库存调整等）。
        """
    response=llm_pipeline(prompt,max_length=512,do_sample=True)[0]['generated_text']
    return response

def dss_system(file,month,promotion,advertising_cost):
    df = load_data(file.name)
    model=train_prediction_model(df)
    input_features={'month':month,'promotion':1 if promotion =='是'else 0,'advertising_cost':advertising_cost}
    sales_pred=predict_sales(model,input_features)
    advice=generate_advice(sales_pred,input_features)
    return sales_pred,advice

st.title=("基于LLM的决策支持系统(DSS)")
st.markdown("### 销售预测与决策建议")
file=st.file_uploader("上传历史数据(CSV格式)",type=["csv"])
month=st.slider("月份",1,12,6)
promotion=st.radio("是否促销",["是","否"],index=0)
advertising_cost=st.number_input("广告成本（元）",value=10000)
if st.button("生成预测与建议"):
    if file is not None:
        sales_pred,advice=dss_system(file,month,promotion,advertising_cost)
        st.write(f"预测销售额:{sales_pred:.2f}元")
        st.write("### LLM决策建议")
        st.write(advice)
    else:
        st.warning("请先上传数据文件！")




