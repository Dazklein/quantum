FROM python:3.11-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -r requirements.txt
RUN chmod +x rag_implementation.py

CMD ["python", "rag_implementation.py"]