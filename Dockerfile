FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-full.txt pyproject.toml ./
# CPU-only torch keeps the image smaller
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-full.txt
COPY . .
RUN pip install --no-cache-dir -e . --no-deps
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
