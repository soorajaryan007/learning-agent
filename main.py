import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class MLLearningAgent:
    def __init__(self, memory_file="ml_memory.json"):
        self.memory_file = memory_file

        # ML model that converts text → vector
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Load memory
        self.memory = self.load_memory()

    # -----------------------------
    # Load memory
    # -----------------------------
    def load_memory(self):
        if os.path.exists(self.memory_file):
            with open(self.memory_file, "r") as f:
                return json.load(f)
        return []

    # -----------------------------
    # Save memory
    # -----------------------------
    def save_memory(self):
        with open(self.memory_file, "w") as f:
            json.dump(self.memory, f, indent=4)

    # -----------------------------
    # Add new training example
    # -----------------------------
    def learn(self, question, answer):
        embedding = self.model.encode(question).tolist()

        self.memory.append({
            "question": question,
            "answer": answer,
            "embedding": embedding
        })

        self.save_memory()
        print("✅ Learned semantically (ML-based).")

    # -----------------------------
    # Predict best answer using ML similarity
    # -----------------------------
    def respond(self, user_input):
        if len(self.memory) == 0:
            print("🤖 I know nothing yet. Teach me first!")
            return

        user_vec = self.model.encode(user_input)

        # Compare with all stored embeddings
        stored_vecs = np.array([m["embedding"] for m in self.memory])
        sims = cosine_similarity([user_vec], stored_vecs)[0]

        best_index = np.argmax(sims)
        best_score = sims[best_index]

        # Threshold for confidence
        if best_score < 0.6:
            print("🤖 I'm not confident. Teach me this one.")
            return

        best_answer = self.memory[best_index]["answer"]

        print(f"🤖 Agent (ML Answer): {best_answer}")
        print(f"📌 Similarity Score: {best_score:.2f}")

    # -----------------------------
    # Training Loop
    # -----------------------------
    def train(self):
        print("\n🎓 ML Learning Agent Started (type 'exit' to stop)\n")

        while True:
            user_input = input("You: ")

            if user_input.lower() == "exit":
                break

            self.respond(user_input)

            feedback = input("Was it correct? (yes/no): ").lower()

            if feedback == "no":
                correct = input("Teach correct response: ")
                self.learn(user_input, correct)

            else:
                print("✅ Good! Agent is improving.\n")


# -----------------------------
# Run Agent
# -----------------------------
agent = MLLearningAgent()
agent.train()
