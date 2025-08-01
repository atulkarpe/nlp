from fastapi import FastAPI,UploadFile,File,Form
import fitz
from transformers import pipeline

app = FastAPI()

summarizer = pipeline('summarization',model="facebook/bart-large-cnn")
qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

@app.get("/")
def test():
    print('you are working my friend')
    return 'test'

def extract_data_from_PDF(pdf_bytes : bytes ) -> str :
    pdf = fitz.open(stream=pdf_bytes,filetype='pdf')
    text=''
    
    for page in pdf:
        text+=page.get_text()

    return text

@app.post('/questionanswer')
async def questionanswer(question : str = Form(...),file : UploadFile = File(...)):

    pdf_bytes = await file.read();   
    text = extract_data_from_PDF(pdf_bytes)

    
    result =qa_pipeline ({
        "question" : question,
        "context" : text[:1000]
    })

    return {
            "answer": result["answer"],
            "score": result["score"],
            "filename": file.filename
        }


@app.post('/upload')
async def upload(file : UploadFile = File(...)):

    pdf_bytes = await file.read();   
    text = extract_data_from_PDF(pdf_bytes)

    text = text[:1024]

    summary  = summarizer(text, max_length=150,min_length=40,do_sample=False)

    return {
        "summary": summary[0]['summary_text'],
        "filename": file.filename
    }