import os
import sys
import logging
import json
from typing import List
from dotenv import load_dotenv
import chromadb
from agents.autonomous_planning_agent import AutonomousPlanningAgent
from accessories.deals import Opportunity
from sklearn.manifold import TSNE
import numpy as np

load_dotenv(override=True)

# Colors for logging
BG_BLUE = "\033[44m"
WHITE = "\033[37m"
RESET = "\033[0m"

# Colors for plot
CATEGORIES = [
    "Appliances",
    "Automotive",
    "Cell_Phones_and_Accessories",
    "Electronics",
    "Musical_Instruments",
    "Office_Products",
    "Tools_and_Home_Improvement",
    "Toys_and_Games",
]
COLORS = ["red", "blue", "brown", "orange", "yellow", "green", "purple", "cyan"]


def init_logging():
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Remove other console handlers without removing the UI handler
    for handler in root.handlers[:]:
        if (
            type(handler) is logging.StreamHandler
            and handler.get_name() != "pricelens_console"
            and handler.stream in (sys.stdout, sys.stderr)
        ):
            root.removeHandler(handler)
            handler.close()

    # Prevent duplicate framework logging handlers
    if any(
        handler.get_name() == "pricelens_console"
        for handler in root.handlers
    ):
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.set_name("pricelens_console")
    handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "[%(asctime)s] [Agents] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S %z",
    )

    handler.setFormatter(formatter)
    root.addHandler(handler)


class DealAgentFramework:
    DB = "products_vectorstore"
    MEMORY_FILENAME = "memory.json"

    def __init__(self):
        init_logging()
        self.memory = self.read_memory()
        self.collection = self.open_collection()
        self.planner = None

    @classmethod
    def open_collection(cls):
        """
        Load and validate the existing product vector database.
        """
        if not os.path.isfile(
            os.path.join(cls.DB, "chroma.sqlite3")
        ):
            raise FileNotFoundError("Product vector database not found")

        client = chromadb.PersistentClient(path=cls.DB)
        collection = client.get_collection("products")

        count = collection.count()

        if count == 0:
            raise ValueError("Product vector database is empty")

        logging.info(f"Vector database loaded with {count} products")

        return collection
    
    def init_agents_as_needed(self):
        if not self.planner:
            self.log("Initializing Agent Framework")
            self.planner = AutonomousPlanningAgent(self.collection)
            self.log("Agent Framework is ready")

    def read_memory(self) -> List[Opportunity]:
        if os.path.exists(self.MEMORY_FILENAME):
            with open(self.MEMORY_FILENAME, "r") as file:
                data = json.load(file)
            opportunities = [Opportunity(**item) for item in data]
            return opportunities
        return []

    def write_memory(self) -> None:
        data = [opportunity.model_dump() for opportunity in self.memory]
        with open(self.MEMORY_FILENAME, "w") as file:
            json.dump(data, file, indent=2)

    @classmethod
    def reset_memory(cls) -> None:
        data = []
        if os.path.exists(cls.MEMORY_FILENAME):
            with open(cls.MEMORY_FILENAME, "r") as file:
                data = json.load(file)
        truncated = data[:2]
        with open(cls.MEMORY_FILENAME, "w") as file:
            json.dump(truncated, file, indent=2)

    def log(self, message: str):
        text = BG_BLUE + WHITE + "[Agent Framework] " + message + RESET
        logging.info(text)

    def run(self) -> List[Opportunity]:
        self.init_agents_as_needed()
        logging.info("Kicking off Planning Agent")
        result = self.planner.plan(memory=self.memory)
        logging.info(f"Planning Agent has completed and returned: {result}")
        if result:
            self.memory.append(result)
            self.write_memory()
        return self.memory

    @classmethod
    def get_plot_data(cls, max_datapoints=2000):
        collection = cls.open_collection()
        result = collection.get(
            include=["embeddings", "documents", "metadatas"], limit=max_datapoints
        )
        vectors = np.array(result["embeddings"])
        if len(vectors) <= 30:
            raise ValueError(
                "Insufficient embeddings for t-SNE visualisation"
            )
        documents = result["documents"]
        categories = [metadata["category"] for metadata in result["metadatas"]]
        colors = [COLORS[CATEGORIES.index(c)] for c in categories]
        tsne = TSNE(n_components=3, random_state=42, n_jobs=-1)
        reduced_vectors = tsne.fit_transform(vectors)
        return documents, reduced_vectors, colors


if __name__ == "__main__":
    DealAgentFramework().run()
