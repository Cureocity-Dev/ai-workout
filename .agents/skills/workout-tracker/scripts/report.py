import argparse
import os
from datetime import datetime
from sqlmodel import Session, select, col
from models import Workout, engine, DB_PATH

def get_history(exercise=None, body_part=None, limit=10):
    if not os.path.exists(DB_PATH):
        print("No database found. Log a workout first!")
        return

    with Session(engine) as session:
        statement = select(Workout)
        if exercise:
            statement = statement.where(col(Workout.exercise).contains(exercise))
        if body_part:
            statement = statement.where(col(Workout.body_part).contains(body_part))
        
        statement = statement.order_by(col(Workout.date).desc()).limit(limit)
        results = session.exec(statement).all()
        
        if not results:
            print("No records found.")
            return

        print(f"{'Date':<16} | {'Part':<10} | {'Exercise':<20} | {'Load':<10} | {'Vol':<5} | {'Rest':<5} | {'Notes'}")
        print("-" * 90)
        for row in results:
            date_str = datetime.fromisoformat(row.date).strftime("%m-%d %H:%M")
            part = row.body_part[:10] if row.body_part else "-"
            ex = row.exercise[:20]
            load = f"{row.weight}{row.unit}"
            vol = f"{row.sets}x{row.reps}"
            rest = f"{row.rest_time}s" if row.rest_time else "-"
            note = row.notes if row.notes else ""
            print(f"{date_str:<16} | {part:<10} | {ex:<20} | {load:<10} | {vol:<5} | {rest:<5} | {note}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", help="Filter by exercise name")
    parser.add_argument("--body_part", help="Filter by body part")
    parser.add_argument("--limit", type=int, default=10, help="Number of records")
    args = parser.parse_args()
    
    get_history(args.exercise, args.body_part, args.limit)
