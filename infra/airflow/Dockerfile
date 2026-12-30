FROM apache/airflow:3.1.6-python3.10
USER root
RUN mkdir -p /opt/airflow/project/data/airflow_demo /opt/airflow/project/data/batch_runs /opt/airflow/home \
 && chown -R 50000:0 /opt/airflow/project/data /opt/airflow/home
USER airflow
COPY infra/airflow/constraints-3.1.6-python3.10.txt /tmp/constraints.txt
RUN pip install --no-cache-dir --constraint /tmp/constraints.txt \
    apache-airflow==3.1.6 apache-airflow-providers-standard==1.10.2 \
    pandas==2.1.4 pyarrow==18.1.0 psycopg2-binary==2.9.11 \
 && pip check
