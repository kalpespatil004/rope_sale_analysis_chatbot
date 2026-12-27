
from main import chatbot
import pandas as pd
import time

# Load dataset
df = pd.read_excel("data/sales_data.xlsx")

# Read questions from text file
with open("test questions.txt", "r", encoding="utf-8") as file:
    questions = [
        line.strip()
        for line in file
        if line.strip() and line.strip()[0].isdigit()
        and ". " in line
    ]

    

print("=" * 70)
print("       ROPE SALES CHATBOT - AUTOMATED TESTING")
print("=" * 70)

print(f"\nTotal questions found: {len(questions)}")

# Test each question
for index, question in enumerate(questions, start=1):

    print("\n" + "=" * 70)
    print(f"TEST {index}/{len(questions)}")
    print("=" * 70)

    print(f"\nQUESTION: {question}")

    try:
        start_time = time.time()

        # Send question to chatbot
        response = chatbot(question, df)

        end_time = time.time()

        print(f"\nCHATBOT RESPONSE:\n{response}")

        print(f"\nResponse Time: {end_time - start_time:.2f} seconds")

    except Exception as e:
        print(f"\nERROR: {e}")

    input("\nPress ENTER to test the next question...")

print("\n" + "=" * 70)
print("          TESTING COMPLETED")
print("=" * 70)
