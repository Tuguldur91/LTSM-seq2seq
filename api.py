from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(CORSMiddleware, allow_origins=["*"])


@app.get("/greet")
def greet(name: str):
    return {"message": f"Hello from Python, {name}!"}


@app.post("/generate")

def generate(query: str):
    pass