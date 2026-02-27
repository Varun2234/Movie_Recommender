# src/data_loader.py
"""
Data loading and cleaning module for the Movie Recommendation Engine.
Handles loading, merging, and preprocessing of TMDB 5000 dataset.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DataLoader:
    """Handles loading and preprocessing of movie datasets."""
    
    def __init__(self, movies_path: str, credits_path: str) -> None:
        """
        Initialize DataLoader with paths to dataset files.
        
        Args:
            movies_path: Path to tmdb_5000_movies.csv
            credits_path: Path to tmdb_5000_credits.csv
        """
        self.movies_path = Path(movies_path)
        self.credits_path = Path(credits_path)
        self.movies_df: Optional[pd.DataFrame] = None
        self.credits_df: Optional[pd.DataFrame] = None
        self.processed_df: Optional[pd.DataFrame] = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load and merge movies and credits datasets.
        
        Returns:
            Merged DataFrame with all movie information
            
        Raises:
            FileNotFoundError: If dataset files are not found
        """
        logger.info("Loading datasets...")
        
        if not self.movies_path.exists():
            raise FileNotFoundError(f"Movies file not found: {self.movies_path}")
        if not self.credits_path.exists():
            raise FileNotFoundError(f"Credits file not found: {self.credits_path}")
            
        self.movies_df = pd.read_csv(self.movies_path)
        self.credits_df = pd.read_csv(self.credits_path)
        
        logger.info(f"Loaded {len(self.movies_df)} movies and {len(self.credits_df)} credits")
        
        # Merge on 'id'
        self.processed_df = pd.merge(
            self.movies_df,
            self.credits_df,
            left_on='id',
            right_on='movie_id',
            how='inner'
        )
        
        if 'title_x' in self.processed_df.columns:
            self.processed_df = self.processed_df.rename(columns={'title_x': 'title'})
            if 'title_y' in self.processed_df.columns:
                self.processed_df = self.processed_df.drop('title_y', axis=1)

        logger.info(f"Merged dataset shape: {self.processed_df.shape}")
        return self.processed_df
    
    @staticmethod
    def _parse_json_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
        """
        Parse JSON string column into Python objects.
        
        Args:
            df: DataFrame containing the column
            column: Name of the column to parse
            
        Returns:
            DataFrame with parsed column
        """
        df[column] = df[column].apply(
            lambda x: json.loads(x) if pd.notna(x) and isinstance(x, str) else []
        )
        return df
    
    def _extract_genres(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract genre names from genres column."""
        df['genres_list'] = df['genres'].apply(
            lambda x: [genre['name'] for genre in x] if isinstance(x, list) else []
        )
        df['genres_str'] = df['genres_list'].apply(lambda x: ' '.join(x))
        return df
    
    def _extract_keywords(self, df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
        """Extract top N keywords."""
        df['keywords_list'] = df['keywords'].apply(
            lambda x: [kw['name'] for kw in x[:top_n]] if isinstance(x, list) else []
        )
        df['keywords_str'] = df['keywords_list'].apply(lambda x: ' '.join(x))
        return df
    
    def _extract_cast(self, df: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
        """Extract top N actors from cast."""
        df['cast_list'] = df['cast'].apply(
            lambda x: [actor['name'] for actor in x[:top_n]] if isinstance(x, list) else []
        )
        df['cast_str'] = df['cast_list'].apply(lambda x: ' '.join(x))
        return df
    
    def _extract_director(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract director from crew."""
        def get_director(crew: list) -> str:
            if not isinstance(crew, list):
                return ""
            for member in crew:
                if member.get('job') == 'Director':
                    return member.get('name', '')
            return ""
        
        df['director'] = df['crew'].apply(get_director)
        return df
    
    def clean_data(self) -> pd.DataFrame:
        """
        Clean and preprocess the merged dataset.
        
        Returns:
            Cleaned DataFrame with extracted features
            
        Raises:
            ValueError: If data hasn't been loaded
        """
        if self.processed_df is None:
            raise ValueError("Data must be loaded before cleaning. Call load_data() first.")
            
        logger.info("Cleaning data...")
        df = self.processed_df.copy()
        
        # Parse JSON columns
        json_columns = ['genres', 'keywords', 'cast', 'crew']
        for col in json_columns:
            df = self._parse_json_column(df, col)
            
        # Extract features
        df = self._extract_genres(df)
        df = self._extract_keywords(df, top_n=5)
        df = self._extract_cast(df, top_n=3)
        df = self._extract_director(df)
        
        # Handle missing values
        df['overview'] = df['overview'].fillna('')
        df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
        
        # Select and rename relevant columns
        columns_to_keep = [
            'id', 'title', 'overview',
            'genres_list', 'keywords_list', 'cast_list', 'director',
            'vote_average', 'vote_count', 'release_date',
            'genres_str', 'keywords_str', 'cast_str'
        ]
        
        df = df[columns_to_keep].copy()
        
        # Remove duplicates and invalid entries
        df = df.dropna(subset=['title'])
        df = df.drop_duplicates(subset=['id'])
        
        self.processed_df = df
        logger.info(f"Cleaned dataset shape: {df.shape}")
        
        return df
    
    def get_summary_statistics(self) -> dict:
        """
        Generate summary statistics of the dataset.
        
        Returns:
            Dictionary containing summary statistics
        """
        if self.processed_df is None:
            raise ValueError("No data available. Run load_data() and clean_data() first.")
            
        stats = {
            'total_movies': len(self.processed_df),
            'avg_rating': self.processed_df['vote_average'].mean(),
            'avg_vote_count': self.processed_df['vote_count'].mean(),
            'date_range': {
                'min': self.processed_df['release_date'].min(),
                'max': self.processed_df['release_date'].max()
            },
            'top_genres': self.processed_df['genres_list'].explode().value_counts().head(5).to_dict(),
            'top_directors': self.processed_df['director'].value_counts().head(5).to_dict(),
            'missing_overviews': self.processed_df['overview'].eq('').sum()
        }
        
        return stats
    
    def save_processed_data(self, output_path: str) -> None:
        """Save processed data to CSV."""
        if self.processed_df is None:
            raise ValueError("No processed data to save.")
        self.processed_df.to_csv(output_path, index=False)
        logger.info(f"Saved processed data to {output_path}")

if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))
    
    from src.data_loader import DataLoader  # Self-import for consistency
    
    loader = DataLoader(
        "data/tmdb_5000_movies.csv",
        "data/tmdb_5000_credits.csv"
    )
    loader.load_data()
    df = loader.clean_data()
    stats = loader.get_summary_statistics()
    print("\nSummary Statistics:")
    for key, value in stats.items():
        print(f"{key}: {value}")