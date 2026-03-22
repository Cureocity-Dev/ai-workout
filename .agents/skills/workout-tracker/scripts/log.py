import argparse
from datetime import datetime
from sqlmodel import Session, select, col
from models import Workout, engine, create_db_and_tables

def get_last_rest_time(exercise: str):
    with Session(engine) as session:
        statement = (
            select(Workout.rest_time)
            .where(Workout.exercise == exercise)
            .where(Workout.rest_time != None)
            .order_by(col(Workout.date).desc())
            .limit(1)
        )
        result = session.exec(statement).first()
        return result

def log_workout(args):
    create_db_and_tables()
    
    # Smart Rest Time Logic
    final_rest_time = args.rest_time
    rest_source = "User input"
    
    if final_rest_time is None:
        last_rest = get_last_rest_time(args.exercise)
        if last_rest:
            final_rest_time = last_rest
            rest_source = "Auto-filled from history"
        else:
            final_rest_time = 60 # Default
            rest_source = "Default"

    # Date handling
    if args.date:
        try:
            # Try to parse ISO format first, or simple YYYY-MM-DD
            if "T" not in args.date:
                workout_date = f"{args.date}T12:00:00" # Default to noon if no time
            else:
                workout_date = args.date
            timestamp = workout_date
        except ValueError:
            print("Invalid date format. Using now.")
            timestamp = datetime.now().isoformat()
    else:
        timestamp = datetime.now().isoformat()
    
    workout = Workout(
        date=timestamp,
        exercise=args.exercise,
        weight=args.weight,
        unit=args.unit,
        sets=args.sets,
        reps=args.reps,
        rest_time=final_rest_time,
        body_part=args.body_part,
        notes=args.notes
    )
    
    with Session(engine) as session:
        session.add(workout)
        session.commit()
        session.refresh(workout)
    
    print(f"✅ Logged: {workout.exercise} ({workout.body_part or 'General'}) {workout.weight}{workout.unit} {workout.sets}x{workout.reps}")
    print(f"⏱️ Rest: {final_rest_time}s ({rest_source})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", required=True, help="Name of the exercise")
    parser.add_argument("--body_part", help="Target muscle group (e.g. Chest, Legs)")
    parser.add_argument("--weight", type=float, required=True, help="Weight")
    parser.add_argument("--unit", default="kg", help="Unit (kg/lb)")
    parser.add_argument("--sets", type=int, required=True)
    parser.add_argument("--reps", type=int, required=True)
    parser.add_argument("--rest_time", type=int, help="Rest time in seconds")
    parser.add_argument("--date", help="Custom date (YYYY-MM-DD)")
    parser.add_argument("--notes", help="Optional notes")
    
    args = parser.parse_args()
    log_workout(args)
