"""Initialize the database schema."""

import logging
from src.database.connection import get_engine
from src.database.models import Base

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup():
    engine = get_engine(echo=True)
    Base.metadata.create_all(engine)
    logger.info("Database tables created successfully.")


if __name__ == "__main__":
    setup()
