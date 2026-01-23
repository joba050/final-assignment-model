import gradio as gr
import pandas as pd
import pickle
import numpy as np

# 1. Load the Model
with open('rf_loan_model.pkl', 'rb') as f:
    model = pickle.load(f)

# 2. The Logic Function
def predict_loan(
        Gender,Married,Dependents,Education,
    Self_Employed,ApplicantIncome,CoapplicantIncome,
    LoanAmount,Loan_Amount_Term,
    Credit_History,Property_Area):
    
    # Pack inputs into a DataFrame
    # The column names must match your CSV file exactly
    input_df = pd.DataFrame([[
        Gender,Married,Dependents,Education,
    Self_Employed,ApplicantIncome,CoapplicantIncome,
    LoanAmount,Loan_Amount_Term,
    Credit_History,Property_Area
    ]],
      columns=[
        'Gender','Married','Dependents','Education',
    'Self_Employed','ApplicantIncome','CoapplicantIncome',
    'LoanAmount','Loan_Amount_Term',
    'Credit_History','Property_Area'
          ])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    # Return formatted result (Clipped 0-5)
    return f"Loan Eligibility Prediction: {'Approved' if prediction == 'Y' else 'Not Approved'}"

# 3. The App Interface
# Defining inputs in a list to keep it clean
inputs = [
    gr.Radio(['M','F'], label='Gender'),
    gr.Radio(['Yes', 'No'], label='Married'),
    gr.Dropdown(['0','1','2','3+'],label='Dependents'),
    gr.Radio(['Graduate','Not Graduate'],label='Education'),
    gr.Radio(['Yes','No'], label='Self Employed'),
    gr.Number(label='Applicant Income'),
    gr.Number(label='Coapplicant Income'),
    gr.Number(label='Loan Amount'),
    gr.Number(label='Loan Amount Term'),
    gr.Radio([1.0, 0.0], label='Credit History'),
    gr.Dropdown(['Urban','Semiurban','Rural'], label='Property Area')
    
]

app = gr.Interface(
    fn=predict_loan,
      inputs=inputs,
        outputs="text", 
        title="Loan eligibility predictor")

app.launch(share=True)