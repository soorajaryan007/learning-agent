import json
import os
import random

class LearningAgent:
    def __init__(self, memory_file="agent_memory.json"):
        self.memory_file = memory_file
        self.memory = self.load_memory()

    # -----------------------------
    # Load memory
    # -----------------------------
    def load_memory(self):
        if os.path.exists(self.memory_file):
            with open(self.memory_file, "r") as f:
                return json.load(f)
        return {}

    # -----------------------------
    # Save memory
    # -----------------------------
    def save_memory(self):
        with open(self.memory_file, "w") as f:
            json.dump(self.memory, f, indent=4)

    # -----------------------------
    # Respond with best learned answer
    # -----------------------------
    def respond(self, user_input):
        if user_input in self.memory:
            responses = self.memory[user_input]

            # Choose response with highest score
            best_response = max(responses, key=lambda r: r["score"])

            print("🤖 Agent (learned):", best_response["text"])
        else:
            print("🤖 Agent (new): I don't know yet. Teach me!")

    # -----------------------------
    # Learn from feedback
    # -----------------------------
    def learn(self, user_input, new_response, reward):
        if user_input not in self.memory:
            self.memory[user_input] = []

        # Check if response already exists
        for r in self.memory[user_input]:
            if r["text"] == new_response:
                r["score"] += reward
                self.save_memory()
                return

        # Add new response with initial reward score
        self.memory[user_input].append({
            "text": new_response,
            "score": reward
        })

        self.save_memory()

    # -----------------------------
    # Training Mode
    # -----------------------------
    def train(self):
        print("\n🎓 Training Mode Started (type 'exit' to stop)\n")

        while True:
            user_input = input("You: ")

            if user_input.lower() == "exit":
                break

            self.respond(user_input)

            feedback = input("Was it correct? (yes/no): ")

            if feedback.lower() == "yes":
                print("✅ Good! Reinforcing...\n")
                self.learn(user_input, self.memory[user_input][0]["text"], reward=1)

            elif feedback.lower() == "no":
                correct_answer = input("Teach correct response: ")
                print("📘 Learning new answer...\n")
                self.learn(user_input, correct_answer, reward=5)

        print("\n🏁 Training Finished! Agent improved.\n")


# -----------------------------
# Run Training
# -----------------------------
agent = LearningAgent()
agent.train()
