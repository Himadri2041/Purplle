import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from importlib import import_module
import torch


class ReIDManager:

    def __init__(self):

        FeatureExtractor = import_module(
            "torchreid.reid.utils"
        ).FeatureExtractor

        self.extractor = FeatureExtractor(
            model_name="osnet_x1_0",
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        self.visitor_db = {}

        self.next_visitor_id = 1

        # tune between 0.7-0.85
        self.similarity_threshold = 0.80

    def create_new_visitor_id(self, embedding=None):

        visitor_id = f"VIS_{self.next_visitor_id:04d}"

        if embedding is not None:
            self.visitor_db[visitor_id] = embedding

        self.next_visitor_id += 1

        return visitor_id

    def get_embedding(self, person_crop):

        features = self.extractor(person_crop)

        embedding = np.array(features).flatten()

        # normalize embedding
        embedding = embedding / (
            np.linalg.norm(embedding) + 1e-12
        )

        return embedding

    def assign_visitor_id(self, embedding):

        if len(self.visitor_db) == 0:
            return self.create_new_visitor_id(embedding)

        best_score = -1
        best_visitor = None

        for visitor_id, stored_embedding in self.visitor_db.items():

            score = cosine_similarity(
                embedding.reshape(1, -1),
                stored_embedding.reshape(1, -1)
            )[0][0]

            if score > best_score:
                best_score = score
                best_visitor = visitor_id

        if best_score > self.similarity_threshold:

            # update gallery embedding
            self.visitor_db[best_visitor] = (
                0.8 * self.visitor_db[best_visitor]
                + 0.2 * embedding
            )

            return best_visitor

        return self.create_new_visitor_id(embedding)