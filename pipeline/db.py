from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from pipeline.config import DATABASE_URL


def make_engine(url: str | None = None):
    return create_engine(url or DATABASE_URL, future=True)


def make_session_factory(engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)
