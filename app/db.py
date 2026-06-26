import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app.config import settings


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, row_factory=dict_row, autocommit=True)
    register_vector(conn)
    return conn


# ponytail: one short-lived connection per call. Fine for a single-node demo.
# Swap to psycopg_pool.ConnectionPool if concurrency matters.
