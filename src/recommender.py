# src/recommender.py
"""
Recommendation engine module.
Provides content-based movie recommendations using TF-IDF and cosine similarity.
"""

import logging
from typing import Optional, Union

import numpy as np
import pandas as pd

from src.feature_engine import FeatureEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class MovieRecommender:
    """Content-based movie recommendation engine."""
    
    def __init__(self, feature_engine: Optional[FeatureEngine] = None) -> None:
        """
        Initialize recommender.
        
        Args:
            feature_engine: Pre-configured FeatureEngine instance
        """
        self.feature_engine = feature_engine or FeatureEngine()
        self.movies_df: Optional[pd.DataFrame] = None
        self.cosine_sim: Optional[np.ndarray] = None
        self.title_to_idx: Optional[dict] = None
        
    def fit(self, df: pd.DataFrame) -> None:
        """
        Fit the recommender with movie data.
        
        Args:
            df: Cleaned DataFrame from DataLoader
        """
        logger.info("Fitting recommender...")
        
        # Store full dataframe for metadata access
        self.movies_df = df.reset_index(drop=True)
        
        # Create title to index mapping (case-insensitive)
        self.title_to_idx = {
            title.lower(): idx 
            for idx, title in enumerate(self.movies_df['title'])
        }
        
        # Fit feature engine and compute similarity
        self.feature_engine.fit_transform(df)
        self.cosine_sim = self.feature_engine.compute_similarity()
        
        logger.info("Recommender fitted successfully.")
    
    def load_pretrained(self, features_dir: str, full_df: pd.DataFrame) -> None:
        """
        Load pre-computed features.
        
        Args:
            features_dir: Directory with saved features
            full_df: Full DataFrame for metadata (not saved in features)
        """
        logger.info("Loading pre-trained model...")
        self.feature_engine.load_features(features_dir)
        self.cosine_sim = self.feature_engine.cosine_sim
        self.movies_df = full_df.reset_index(drop=True)
        
        self.title_to_idx = {
            title.lower(): idx 
            for idx, title in enumerate(self.movies_df['title'])
        }
        logger.info("Pre-trained model loaded.")
    
    def _find_movie_idx(self, title: str) -> int:
        """
        Find movie index by title (case-insensitive, partial matching).
        
        Args:
            title: Movie title to search for
            
        Returns:
            Index of the movie
            
        Raises:
            ValueError: If movie not found
        """
        title_lower = title.lower()
        
        # Exact match
        if title_lower in self.title_to_idx:
            return self.title_to_idx[title_lower]
        
        # Partial match
        matches = [
            (idx, t) for t, idx in self.title_to_idx.items() 
            if title_lower in t or t in title_lower
        ]
        
        if matches:
            # Return best match (shortest title containing query)
            matches.sort(key=lambda x: len(x[1]))
            logger.info(f"Partial match found: '{matches[0][1]}' for query '{title}'")
            return matches[0][0]
        
        raise ValueError(f"Movie '{title}' not found in database.")
    
    def get_recommendations(
        self, 
        title: str, 
        n: int = 10,
        hybrid: bool = False,
        rating_weight: float = 0.3
    ) -> list[dict]:
        """
        Get movie recommendations based on content similarity.
        
        Args:
            title: Movie title to base recommendations on
            n: Number of recommendations to return
            hybrid: Whether to use hybrid scoring (similarity + rating)
            rating_weight: Weight for rating in hybrid score (0-1)
            
        Returns:
            List of recommendation dictionaries
            
        Raises:
            ValueError: If movie not found or invalid parameters
        """
        if self.cosine_sim is None or self.movies_df is None:
            raise ValueError("Recommender not fitted. Call fit() or load_pretrained() first.")
        
        if not isinstance(n, int) or n < 1:
            raise ValueError("Parameter 'n' must be a positive integer.")
        
        if not 0 <= rating_weight <= 1:
            raise ValueError("rating_weight must be between 0 and 1.")
        
        # Find movie index
        try:
            idx = self._find_movie_idx(title)
        except ValueError as e:
            raise ValueError(str(e))
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort by similarity
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N (excluding the movie itself)
        sim_scores = sim_scores[1:n+1]
        movie_indices = [i[0] for i in sim_scores]
        similarities = [i[1] for i in sim_scores]
        
        # Build results
        recommendations = []
        for i, movie_idx in enumerate(movie_indices):
            movie = self.movies_df.iloc[movie_idx]
            
            # Calculate hybrid score if requested
            similarity_score = float(similarities[i])
            if hybrid:
                # Normalize rating to 0-1 scale
                normalized_rating = movie['vote_average'] / 10.0
                # Combine scores
                hybrid_score = (
                    (1 - rating_weight) * similarity_score + 
                    rating_weight * normalized_rating
                )
            else:
                hybrid_score = similarity_score
            
            rec = {
                'title': movie['title'],
                'genres': movie['genres_list'],
                'director': movie['director'],
                'vote_average': float(movie['vote_average']),
                'similarity_score': round(similarity_score, 4),
                'hybrid_score': round(hybrid_score, 4) if hybrid else None
            }
            recommendations.append(rec)
        
        # Sort by hybrid score if using hybrid mode
        if hybrid:
            recommendations.sort(key=lambda x: x['hybrid_score'], reverse=True)
        
        return recommendations
    
    def get_genre_recommendations(
        self, 
        genres: Union[str, list[str]], 
        n: int = 10,
        min_votes: int = 50
    ) -> list[dict]:
        """
        Get top movies by genre(s).
        
        Args:
            genres: Genre name or list of genre names
            n: Number of recommendations
            min_votes: Minimum vote count for reliability
            
        Returns:
            List of top-rated movies in specified genre(s)
        """
        if self.movies_df is None:
            raise ValueError("Recommender not fitted.")
        
        if isinstance(genres, str):
            genres = [genres]
        
        genres_lower = [g.lower() for g in genres]
        
        # Filter movies containing any of the specified genres
        mask = self.movies_df['genres_list'].apply(
            lambda x: any(g.lower() in [genre.lower() for genre in x] 
                         for g in genres_lower)
        )
        
        # Also filter by minimum votes
        mask = mask & (self.movies_df['vote_count'] >= min_votes)
        
        filtered = self.movies_df[mask].copy()
        
        if filtered.empty:
            return []
        
        # Sort by vote_average (descending), then by vote_count
        filtered = filtered.sort_values(
            by=['vote_average', 'vote_count'], 
            ascending=[False, False]
        )
        
        # Return top N
        results = []
        for _, movie in filtered.head(n).iterrows():
            results.append({
                'title': movie['title'],
                'genres': movie['genres_list'],
                'director': movie['director'],
                'vote_average': float(movie['vote_average']),
                'vote_count': int(movie['vote_count']),
                'release_year': pd.to_datetime(movie['release_date']).year 
                               if pd.notna(movie['release_date']) else None
            })
        
        return results
    
    def search_movies(self, query: str, limit: int = 20) -> list[dict]:
        """
        Search movies by title (partial match).
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            List of matching movies
        """
        if self.movies_df is None:
            raise ValueError("Recommender not fitted.")
        
        query_lower = query.lower()
        mask = self.movies_df['title'].str.lower().str.contains(query_lower, na=False)
        results = self.movies_df[mask].head(limit)
        
        return [
            {
                'id': int(row['id']),
                'title': row['title'],
                'genres': row['genres_list'],
                'director': row['director'],
                'vote_average': float(row['vote_average']),
                'release_year': pd.to_datetime(row['release_date']).year 
                               if pd.notna(row['release_date']) else None
            }
            for _, row in results.iterrows()
        ]
    
    def get_movie_details(self, movie_id: int) -> Optional[dict]:
        """
        Get detailed information about a specific movie.
        
        Args:
            movie_id: TMDB movie ID
            
        Returns:
            Movie details dictionary or None if not found
        """
        if self.movies_df is None:
            raise ValueError("Recommender not fitted.")
        
        movie = self.movies_df[self.movies_df['id'] == movie_id]
        
        if movie.empty:
            return None
        
        row = movie.iloc[0]
        return {
            'id': int(row['id']),
            'title': row['title'],
            'overview': row['overview'],
            'genres': row['genres_list'],
            'keywords': row['keywords_list'],
            'cast': row['cast_list'],
            'director': row['director'],
            'vote_average': float(row['vote_average']),
            'vote_count': int(row['vote_count']),
            'release_date': str(row['release_date']) if pd.notna(row['release_date']) else None
        }

if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))
    
    from src.data_loader import DataLoader
    from src.recommender import MovieRecommender
    
    loader = DataLoader("data/tmdb_5000_movies.csv", "data/tmdb_5000_credits.csv")
    loader.load_data()
    df = loader.clean_data()
    
    recommender = MovieRecommender()
    recommender.fit(df)
    
    print("\nRecommendations for 'The Dark Knight':")
    recs = recommender.get_recommendations("The Dark Knight", n=5)
    for rec in recs:
        print(f"- {rec['title']} (Similarity: {rec['similarity_score']})")