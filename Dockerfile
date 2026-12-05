FROM python:3.12-slim
WORKDIR /srv
# libgomp1 : requis par XGBoost et LightGBM sur les images slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Entraîne les 6 modèles à la construction (sinon chaque spécialité attend à sa première ouverture)
RUN python train_all.py --force
ENV PORT=8501
EXPOSE 8501
# Pensez à définir DOCTOR_CODE (code d'invitation des médecins) et à monter /srv/storage en volume
HEALTHCHECK CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/_stcore/health')"
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
