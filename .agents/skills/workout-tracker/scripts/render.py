import argparse
import os
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
from sqlmodel import Session, select, col
from models import Workout, engine, DB_PATH

def render_history(exercise=None, limit=15, output_path="/tmp/workout_report.png"):
    if not os.path.exists(DB_PATH):
        print("No database found.")
        return

    with Session(engine) as session:
        statement = select(Workout)
        if exercise:
            statement = statement.where(col(Workout.exercise).contains(exercise))
        
        # Sort by Date DESC, then ID DESC
        statement = statement.order_by(col(Workout.date).desc(), col(Workout.id).desc()).limit(limit)
        results = session.exec(statement).all()
        
        if not results:
            print("No records found.")
            return

    # Oldest -> Newest
    results.reverse()

    data = []
    for row in results:
        notes = row.notes if row.notes else ""
        notes = notes.replace("Drop set part", "Drop")
        # Wrap notes text to max 15 chars per line
        notes = "\n".join(textwrap.wrap(notes, width=15))
        
        entry = {
            "Date": row.date[5:10], # MM-DD
            "Part": row.body_part or "-",
            "Weight": f"{int(row.weight)}",
            "Reps": f"{row.reps}",
            "Rest": f"{row.rest_time}s" if row.rest_time is not None else "-",
            "Notes": notes
        }
        data.append(entry)

    df = pd.DataFrame(data)
    
    # Reorder columns
    cols = ["Date", "Part", "Weight", "Reps", "Rest", "Notes"]
    # If no exercise filter, add Exercise column back (not handled here for simplicity as per request)
    # But usually user asks for specific exercise history.
    
    df = df[cols]

    # Plotting - Mobile Portrait Optimized
    fig_width = 6.0 
    # Calculate dynamic height based on row wrapping
    # Base height + extra for wrapping lines
    # Count max lines in any cell for each row (approximate)
    total_lines = 0
    for i in range(len(df)):
        notes_lines = df.iloc[i]["Notes"].count("\n") + 1
        total_lines += max(1, notes_lines)
    
    fig_height = total_lines * 0.5 + 1.5 
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')

    # Column Widths (Total ~ 1.0)
    # Date: 0.15, Part: 0.12, Weight: 0.12, Reps: 0.08, Rest: 0.1, Notes: 0.43
    col_widths = [0.15, 0.12, 0.15, 0.08, 0.1, 0.4]

    # Create table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        colWidths=col_widths,
        cellLoc='center',
        loc='center',
        colColours=["#40466e"] * len(df.columns)
    )

    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    # Scale height based on content density? 
    # Actually just a fixed scale is safer with variable height rows support (which matplotlib lacks natively)
    # Matplotlib table rows are fixed height. We need to trick it or just accept average.
    # Let's make rows taller to accommodate wrapping.
    table.scale(1.0, 2.5) 

    # Header text styling
    for (row, col_idx), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(color='white', weight='bold')
            cell.set_edgecolor('white')
        else:
            cell.set_edgecolor('#dddddd')
            if row % 2 == 0:
                cell.set_facecolor('#f5f5f5')

    plt.title(f"Workout History: {exercise or 'All'}", pad=20, fontsize=14, weight='bold')
    plt.tight_layout()
    
    print(f"Saving image to {output_path}...")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", help="Filter by exercise name")
    parser.add_argument("--output", default="/tmp/workout_report.png", help="Output path")
    args = parser.parse_args()
    
    render_history(args.exercise, output_path=args.output)
