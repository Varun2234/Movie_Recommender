# src/feature_engine.py
"""
Feature engineering module for the Movie Recommendation Engine.
Handles text preprocessing, TF-IDF vectorization, and similarity computation.
"""

import logging
import pickle
import re
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class FeatureEngine:
    """Handles feature engineering and similarity computation."""
    
    def __init__(self, max_features: int = 5000) -> None:
        """
        Initialize FeatureEngine.
        
        Args:
            max_features: Maximum number of TF-IDF features
        """
        self.max_features = max_features
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[csr_matrix] = None
        self.cosine_sim: Optional[np.ndarray] = None
        self.movies_df: Optional[pd.DataFrame] = None
        
    @staticmethod
    def _preprocess_text(text: str) -> str:
        """
        Preprocess text: lowercase and remove special characters.
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        if pd.isna(text):
            return ""
        # Convert to lowercase
        text = text.lower()
        # Remove special characters, keep only alphanumeric and spaces
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
        
    def _create_combined_features(self, df: pd.DataFrame) -> pd.Series:
        """
        Combine text features into a single string.
        
        Args:
            df: DataFrame with movie data
            
        Returns:
            Series of combined text features
        """
        # Combine all text features with weights (repeat important features)
        combined = (
            df['overview'].apply(self._preprocess_text) + ' ' +
            df['genres_str'].apply(self._preprocess_text) + ' ' +
            df['keywords_str'].apply(self._preprocess_text) + ' ' +
            df['cast_str'].apply(self._preprocess_text) + ' ' +
            df['director'].apply(self._preprocess_text) + ' ' +
            df['genres_str'].apply(self._preprocess_text) + ' ' +  # Weight genres more
            df['keywords_str'].apply(self._preprocess_text)         # Weight keywords more
        )
        return combined
    
    def fit_transform(self, df: pd.DataFrame) -> csr_matrix:
        """
        Fit TF-IDF vectorizer and transform data.
        
        Args:
            df: Cleaned DataFrame from DataLoader
            
        Returns:
            TF-IDF matrix
        """
        logger.info("Creating combined features...")
        self.movies_df = df.reset_index(drop=True)
        
        # Create combined features
        combined_features = self._create_combined_features(df)
        
        logger.info(f"Fitting TF-IDF with max_features={self.max_features}...")
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            stop_words='english',
            ngram_range=(1, 2),  # Include bigrams for better context
            min_df=2,            # Ignore terms that appear in less than 2 documents
            max_df=0.8           # Ignore terms that appear in more than 80% of documents
        )
        
        self.tfidf_matrix = self.vectorizer.fit_transform(combined_features)
        logger.info(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        
        return self.tfidf_matrix
    
    def compute_similarity(self) -> np.ndarray:
        """
        Compute cosine similarity matrix.
        
        Returns:
            Cosine similarity matrix
            
        Raises:
            ValueError: If TF-IDF matrix hasn't been computed
        """
        if self.tfidf_matrix is None:
            raise ValueError("TF-IDF matrix must be computed first. Call fit_transform() first.")
            
        logger.info("Computing cosine similarity matrix...")
        # Compute cosine similarity in batches to manage memory
        batch_size = 1000
        n_samples = self.tfidf_matrix.shape[0]
        
        if n_samples <= batch_size:
            self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        else:
            # For large datasets, compute on demand or use approximate methods
            logger.info("Large dataset detected, computing full similarity matrix...")
            self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
            
        logger.info(f"Similarity matrix shape: {self.cosine_sim.shape}")
        return self.cosine_sim
    
    def save_features(self, output_dir: str) -> None:
        """
        Save vectorizer, TF-IDF matrix, and similarity matrix to disk.
        
        Args:
            output_dir: Directory to save files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving features to {output_dir}...")
        
        # Save vectorizer
        joblib.dump(self.vectorizer, output_path / 'tfidf_vectorizer.joblib')
        
        # Save TF-IDF matrix
        save_npz(output_path / 'tfidf_matrix.npz', self.tfidf_matrix)
        
        # Save similarity matrix
        np.save(output_path / 'cosine_sim.npy', self.cosine_sim)
        
        # Save movie metadata (without the large text columns for efficiency)
        metadata = self.movies_df[['id', 'title', 'vote_average', 'vote_count', 
                                   'genres_list', 'director']].copy()
        metadata.to_pickle(output_path / 'movies_metadata.pkl')
        
        logger.info("Features saved successfully.")
    
    def load_features(self, input_dir: str) -> None:
        """
        Load pre-computed features from disk.
        
        Args:
            input_dir: Directory containing saved features
        """
        input_path = Path(input_dir)
        
        logger.info(f"Loading features from {input_dir}...")
        
        self.vectorizer = joblib.load(input_path / 'tfidf_vectorizer.joblib')
        self.tfidf_matrix = load_npz(input_path / 'tfidf_matrix.npz')
        self.cosine_sim = np.load(input_path / 'cosine_sim.npy')
        self.movies_df = pd.read_pickle(input_path / 'movies_metadata.pkl')
        
        logger.info("Features loaded successfully.")
        logger.info(f"Loaded matrix shape: {self.tfidf_matrix.shape}")
    
    def get_feature_names(self) -> list:
        """Get TF-IDF feature names."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted yet.")
        return self.vectorizer.get_feature_names_out().tolist()

if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))
    
    from src.data_loader import DataLoader
    from src.feature_engine import FeatureEngine
    
    loader = DataLoader("data/tmdb_5000_movies.csv", "data/tmdb_5000_credits.csv")
    loader.load_data()
    df = loader.clean_data()
    
    engine = FeatureEngine(max_features=5000)
    engine.fit_transform(df)
    engine.compute_similarity()
    engine.save_features("data/processed")