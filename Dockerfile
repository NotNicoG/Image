FROM python:3.12-slim
WORKDIR /app
# LaTeX, so the solutions PDF has properly typeset equations
RUN apt-get update && apt-get install -y --no-install-recommends \
        texlive-latex-base texlive-latex-recommended texlive-fonts-recommended lmodern \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pagepicker pagepicker
COPY fonts fonts
COPY bot.py solver.py pdf_report.py latex_report.py big_download.py ./
CMD ["python", "bot.py"]
