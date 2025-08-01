FROM apache/airflow:2.10.0


RUN pip install -U pip --upgrade pip
# Install Python dependencies

COPY docker_airflow/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src /opt/airflow/src

# Set working directory
WORKDIR /opt/airflow

