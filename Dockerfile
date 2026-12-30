FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# build the data and models here, so visitors never wait for training
RUN python prepare.py
ENV PORT=7860
EXPOSE 7860
CMD streamlit run App.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
