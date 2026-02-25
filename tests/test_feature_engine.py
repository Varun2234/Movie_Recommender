# tests/test_feature_engine.py
"""
Tests for feature_engine module.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feature_engine import FeatureEngine


@pytest.fixture
def sample_df():
    """Create sample DataFrame for feature engineering."""
    return pd.DataFrame({
        'id': [1, 2, 3],
        'title': ['Movie A', 'Movie B', 'Movie C'],
        'overview': ['A great action movie', 'A funny comedy', 'A dramatic story'],
        'genres_str': ['Action Drama', 'Comedy', 'Drama'],
        'keywords_str': ['hero battle', 'funny laugh', 'emotional sad'],
        'cast_str': ['Actor1 Actor2', 'Actor3', 'Actor4 Actor5'],
        'director': ['Director1', 'Director2', 'Director3'],
        'genres_list': [['Action', 'Drama'], ['Comedy'], ['Drama']],
        'keywords_list': [['hero', 'battle'], ['funny'], ['emotional']],
        'cast_list': [['Actor1', 'Actor2'], ['Actor3'], ['Actor4']],
        'vote_average': [8.0, 7.0, 6.0],
        'vote_count': [100, 50, 25],
        'release_date': pd.to_datetime(['2020-01-01', '2019-01-01', '2018-01-01'])
    })


def test_preprocess_text():
    """Test text preprocessing."""
    engine = FeatureEngine()
    
    assert engine._preprocess_text("Hello World!") == "hello world"
    assert engine._preprocess_text("Test@#$%123") == "test 123"
    assert engine._preprocess_text("") == ""
    assert engine._preprocess_text(None) == ""


def test_fit_transform(sample_df):
    """Test TF-IDF fitting."""
    engine = FeatureEngine(max_features=100)
    matrix = engine.fit_transform(sample_df)
    
    assert matrix.shape[0] == 3  # 3 movies
    assert matrix.shape[1] <= 100  # max features
    assert engine.vectorizer is not None
    assert engine.movies_df is not None


def test_compute_similarity(sample_df):
    """Test similarity computation."""
    engine = FeatureEngine(max_features=100)
    engine.fit_transform(sample_df)
    sim_matrix = engine.compute_similarity()
    
    assert sim_matrix.shape == (3, 3)
    assert sim_matrix.shape == (3, 3)
    assert np.all(sim_matrix >= 0) and np.all(sim_matrix <= 1)  
    # Check that at least some similarities exist (not all zeros)
    assert sim_matrix.sum() > 0 # Diagonal should be 1
    assert np.all(sim_matrix >= 0) and np.all(sim_matrix <= 1)


def test_save_and_load_features(sample_df):
    """Test saving and loading features."""
    engine = FeatureEngine(max_features=50)
    engine.fit_transform(sample_df)
    engine.compute_similarity()
    
    with tempfile.TemporaryDirectory() as tmpdir:
        engine.save_features(tmpdir)
        
        # Check files exist
        assert (Path(tmpdir) / 'tfidf_vectorizer.joblib').exists()
        assert (Path(tmpdir) / 'tfidf_matrix.npz').exists()
        assert (Path(tmpdir) / 'cosine_sim.npy').exists()
        
        # Load in new engine
        new_engine = FeatureEngine()
        new_engine.load_features(tmpdir)
        
        assert new_engine.vectorizer is not None
        assert new_engine.tfidf_matrix is not None
        assert new_engine.cosine_sim is not None
        assert new_engine.movies_df is not None


def test_compute_similarity_before_fit():
    """Test that computing similarity before fit raises error."""
    engine = FeatureEngine()
    
    with pytest.raises(ValueError):
        engine.compute_similarity()