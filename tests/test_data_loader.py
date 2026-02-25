# tests/test_data_loader.py
"""
Tests for data_loader module.
"""

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import DataLoader


@pytest.fixture
def sample_movies_data():
    """Create sample movies data."""
    return pd.DataFrame({
        'id': [1, 2, 3],
        'title': ['Movie A', 'Movie B', 'Movie C'],
        'overview': ['Overview A', 'Overview B', ''],
        'genres': [
            json.dumps([{'id': 1, 'name': 'Action'}, {'id': 2, 'name': 'Drama'}]),
            json.dumps([{'id': 3, 'name': 'Comedy'}]),
            json.dumps([])
        ],
        'keywords': [
            json.dumps([{'id': 1, 'name': 'hero'}, {'id': 2, 'name': 'battle'}]),
            json.dumps([{'id': 3, 'name': 'funny'}]),
            json.dumps([])
        ],
        'vote_average': [8.5, 7.0, 6.5],
        'vote_count': [1000, 500, 100],
        'release_date': ['2020-01-01', '2019-06-15', '2018-12-20']
    })


@pytest.fixture
def sample_credits_data():
    """Create sample credits data."""
    return pd.DataFrame({
        'movie_id': [1, 2, 3],
        'title': ['Movie A', 'Movie B', 'Movie C'],
        'cast': [
            json.dumps([
                {'name': 'Actor 1', 'order': 0},
                {'name': 'Actor 2', 'order': 1},
                {'name': 'Actor 3', 'order': 2}
            ]),
            json.dumps([{'name': 'Actor 4', 'order': 0}]),
            json.dumps([])
        ],
        'crew': [
            json.dumps([{'name': 'Director 1', 'job': 'Director'}]),
            json.dumps([{'name': 'Director 2', 'job': 'Director'}]),
            json.dumps([{'name': 'Producer 1', 'job': 'Producer'}])
        ]
    })


@pytest.fixture
def temp_data_files(sample_movies_data, sample_credits_data):
    """Create temporary CSV files for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        movies_path = Path(tmpdir) / "movies.csv"
        credits_path = Path(tmpdir) / "credits.csv"
        
        sample_movies_data.to_csv(movies_path, index=False)
        sample_credits_data.to_csv(credits_path, index=False)
        
        yield movies_path, credits_path


def test_load_data(temp_data_files):
    """Test data loading and merging."""
    movies_path, credits_path = temp_data_files
    loader = DataLoader(movies_path, credits_path)
    
    df = loader.load_data()
    
    assert len(df) == 3
    assert 'title_x' in df.columns or 'title' in df.columns
    assert 'cast' in df.columns


def test_clean_data(temp_data_files):
    """Test data cleaning and feature extraction."""
    movies_path, credits_path = temp_data_files
    loader = DataLoader(movies_path, credits_path)
    loader.load_data()
    
    df = loader.clean_data()
    
    assert 'genres_list' in df.columns
    assert 'keywords_list' in df.columns
    assert 'cast_list' in df.columns
    assert 'director' in df.columns
    
    # Check specific extractions
    assert df.iloc[0]['genres_list'] == ['Action', 'Drama']
    assert df.iloc[0]['cast_list'] == ['Actor 1', 'Actor 2', 'Actor 3']
    assert df.iloc[0]['director'] == 'Director 1'
    assert df.iloc[2]['director'] == ''  # No director


def test_summary_statistics(temp_data_files):
    """Test summary statistics generation."""
    movies_path, credits_path = temp_data_files
    loader = DataLoader(movies_path, credits_path)
    loader.load_data()
    loader.clean_data()
    
    stats = loader.get_summary_statistics()
    
    assert stats['total_movies'] == 3
    assert 'avg_rating' in stats
    assert 'top_genres' in stats


def test_file_not_found():
    """Test handling of missing files."""
    loader = DataLoader("nonexistent.csv", "also_nonexistent.csv")
    
    with pytest.raises(FileNotFoundError):
        loader.load_data()


def test_clean_before_load():
    """Test that cleaning before loading raises error."""
    loader = DataLoader("dummy.csv", "dummy.csv")
    
    with pytest.raises(ValueError):
        loader.clean_data()