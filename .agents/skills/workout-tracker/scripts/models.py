from typing import Optional
from sqlmodel import Field, SQLModel, create_engine
import os

# Define the data model
class Workout(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    date: str
    exercise: str
    weight: float
    unit: str = "kg"
    sets: int
    reps: int
    rest_time: Optional[int] = None
    body_part: Optional[str] = None
    notes: Optional[str] = None

# Database Setup
DB_FILE = "workout.db"
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), DB_FILE)
sqlite_url = f"sqlite:///{DB_PATH}"

engine = create_engine(sqlite_url)

def create_db_and_tables():
    SQLModel.metadata.create_all(engine)
