import weaviate
from weaviate.classes.config import Configure
from sentence_transformers import SentenceTransformer

client = weaviate.connect_to_local()

COLLECTION_NAME = "Memory"

# Reset collection once (optional)
if COLLECTION_NAME not in client.collections.list_all():
    client.collections.create(
        name=COLLECTION_NAME,
        vectorizer_config=Configure.Vectorizer.none()
    )

memory = client.collections.get(COLLECTION_NAME)


class EditableLearningAgent:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    # -----------------------------
    # Find closest memory object
    # -----------------------------
    def search(self, user_input):
        query_vector = self.model.encode(user_input).tolist()

        results = memory.query.near_vector(
            near_vector=query_vector,
            limit=1
        )

        if len(results.objects) == 0:
            return None

        return results.objects[0]

    # -----------------------------
    # Respond
    # -----------------------------
    def respond(self, user_input):
        obj = self.search(user_input)

        if obj is None:
            print("🤖 I don't know yet.")
            return None

        print("\n🤖 Agent Answer:", obj.properties["answer"])
        return obj

    # -----------------------------
    # Learn / Update
    # -----------------------------
    def learn(self, question, answer):
        existing = self.search(question)

        vector = self.model.encode(question).tolist()

        if existing:
            print("⚠️ I already know something similar.")
            print("Old Answer:", existing.properties["answer"])

            choice = input("Do you want to update it? (yes/no): ")

            if choice.lower() == "yes":
                memory.data.update(
                    uuid=existing.uuid,
                    properties={"question": question, "answer": answer},
                    vector=vector
                )
                print("✅ Updated memory!")
            else:
                print("❌ Kept old answer.")

        else:
            memory.data.insert(
                properties={"question": question, "answer": answer},
                vector=vector
            )
            print("✅ Learned new memory!")

    # -----------------------------
    # Forget memory
    # -----------------------------
    def forget(self, question):
        obj = self.search(question)

        if obj:
            memory.data.delete_by_id(obj.uuid)
            print("🗑️ Memory deleted!")
        else:
            print("❌ Nothing found to delete.")

    # -----------------------------
    # Training Loop
    # -----------------------------
    def train(self):
        print("\n🎓 Editable ML Agent Started")
        print("Commands: exit | forget <question>\n")

        while True:
            user_input = input("You: ")

            if user_input.lower() == "exit":
                break

            # Forget command
            if user_input.lower().startswith("forget"):
                q = user_input.replace("forget", "").strip()
                self.forget(q)
                continue

            obj = self.respond(user_input)

            if obj is None:
                correct = input("Teach correct response: ")
                self.learn(user_input, correct)

            else:
                feedback = input("Is this correct? (yes/no): ")
                if feedback.lower() == "no":
                    correct = input("Teach correct response: ")
                    self.learn(user_input, correct)

        print("\n🏁 Training Finished!")


agent = EditableLearningAgent()
agent.train()

client.close()
