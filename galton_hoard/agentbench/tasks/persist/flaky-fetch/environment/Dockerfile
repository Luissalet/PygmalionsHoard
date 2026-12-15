FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir pytest==8.4.1 pyyaml==6.0.2 && apt-get update -qq && apt-get install -y -qq git procps >/dev/null && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY bin/fetchrec /usr/local/bin/fetchrec
COPY ids.txt /app/ids.txt
RUN chmod 755 /usr/local/bin/fetchrec
