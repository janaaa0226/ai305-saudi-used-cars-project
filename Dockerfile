# Task 4: Docker image for the used cars API (FastAPI)
FROM python:3.12-slim

WORKDIR /app

# install the libraries first (this layer is cached if requirements.txt doesn't change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy the app and the saved models
COPY app.py preprocess.py ./
COPY models/ ./models/

# show Python logs right away in "docker logs"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
