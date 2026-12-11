FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# LibreOffice converts legacy .doc / .xls uploads to .docx / .xlsx before they are parsed; ffmpeg prepares audio and video for speech-to-text.
RUN apt-get update     && apt-get install -y --no-install-recommends libreoffice-writer libreoffice-calc fonts-dejavu-core ffmpeg     && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Source is bind-mounted over /app by docker-compose for development.
COPY . .

EXPOSE 8000
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
